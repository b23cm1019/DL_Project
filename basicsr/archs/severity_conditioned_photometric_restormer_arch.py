"""Arm PH (photometric maps): S1 / V3-new's map restorer plus two closed-form, per-PIXEL photometric maps.

Gap it targets: the analyzer's dense map is 8x8 cells x 4 categorical bins, but how dark a pixel is and how much
of its local detail is noise vary within 8 px, and the darker a pixel the lower its signal-to-noise ratio (the
dark x noise interaction that neither the Sev10D labels nor the map represent). Both are MEASURED here from the
restorer's own input, with no labels, no learned estimator and no cache:

  L   = box mean (k_illum x k_illum) of max(R, G, B)                    illumination (Retinex "bright channel")
  SNR = log10((m + eps) / (n + eps)) / 2 with m = box mean (k_snr) of the grey image and n = box mean (k_snr) of
        |grey - m|                                                       signal-to-noise ratio (as in SNR-Aware,
                                                                         CVPR 2022, with a log scale)
Local filters only, so a training crop and the full test image give the same values (no crop / full mismatch).

Where they enter (all new layers zero-initialised, so at init this network == SeverityConditionedMapRestormer):
  * EARLY: photo_embed, a 3x3 conv 2 -> dim added to the patch embedding (= a 5-channel patch embedding whose two
    extra input channels start at zero; kept as a separate module so the Stage 2 checkpoint loads unchanged).
    Every encoder level then sees brightness and noise context.
  * LATE, at full resolution: photo_film[i] = 3x3 conv (2 -> hidden) -> GELU -> 1x1 conv (hidden -> 2C, zero-init),
    a per-pixel scale / shift ADDED to the global + map FiLM at the three full-resolution sites (encoder skip 1,
    decoder level 1, refinement), where the 8x8 map is upsampled 8x and per-pixel denoising decisions are made:
       x <- x * (1 + gamma_g + gamma_m + gamma_p) + (beta_g + beta_m + beta_p)
The photometric path runs in fp32 (as the FiLM path), outside bf16 autocast.
"""
import torch
import torch.nn.functional as F
from torch import nn

from basicsr.archs.severity_conditioned_map_restormer_arch import SeverityConditionedMapRestormer
from basicsr.utils.registry import ARCH_REGISTRY


def _box_mean(x, k):
    pad = k // 2
    if min(x.shape[-2:]) > pad:
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    else:
        x = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    return F.avg_pool2d(x, k, stride=1)


def photometric_maps(image, k_illum=15, k_snr=5, eps=1e-3):
    """image [B, 3, H, W] in [0, 1] -> [B, 2, H, W] fp32: (illumination L in [0, 1], SNR = log10 ratio / 2)."""
    x = image.float().clamp(0, 1)
    illum = _box_mean(x.amax(1, keepdim=True), k_illum)
    grey = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    mean = _box_mean(grey, k_snr)
    noise = _box_mean((grey - mean).abs(), k_snr)
    snr = torch.log10((mean + eps) / (noise + eps)) / 2.0
    return torch.cat([illum, snr], 1)


class _PhotoFiLM(nn.Module):
    def __init__(self, channels, hidden=32):
        super().__init__()
        self.hidden = nn.Conv2d(2, hidden, 3, padding=1)
        self.act = nn.GELU()
        self.out = nn.Conv2d(hidden, 2 * channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, photo):
        return self.out(self.act(self.hidden(photo)))


@ARCH_REGISTRY.register()
class SeverityConditionedPhotometricRestormer(SeverityConditionedMapRestormer):
    def __init__(self, *args, photo_illum_kernel=15, photo_snr_kernel=5, photo_hidden=32, **kwargs):
        super().__init__(*args, **kwargs)
        dim = self.patch_embed.proj.out_channels
        self.photo_illum_kernel, self.photo_snr_kernel = photo_illum_kernel, photo_snr_kernel
        # Module names start with "photo" (a condition parameter group in SeverityFullFinetuneModel).
        self.photo_embed = nn.Conv2d(2, dim, 3, padding=1, bias=False)
        nn.init.zeros_(self.photo_embed.weight)
        # full-resolution sites: encoder skip 1 (dim), decoder level 1 (2 dim), refinement (2 dim)
        self.photo_film = nn.ModuleList([_PhotoFiLM(c, photo_hidden) for c in (dim, dim * 2, dim * 2)])

    def _photo(self, image):
        with torch.autocast(device_type=image.device.type, enabled=False):
            return photometric_maps(image, self.photo_illum_kernel, self.photo_snr_kernel)

    def _encode_photo(self, image, photo):
        embedded = self.patch_embed(image) + self.photo_embed(photo.to(image.dtype))
        out_enc_level1 = self.encoder_level1(embedded)
        out_enc_level2 = self.encoder_level2(self.down1_2(out_enc_level1))
        out_enc_level3 = self.encoder_level3(self.down2_3(out_enc_level2))
        latent = self.latent(self.down3_4(out_enc_level3))
        return (out_enc_level1, out_enc_level2, out_enc_level3), latent

    @staticmethod
    def _modulate_px(film, conv, feature, e, e_map, photo_film, photo):
        """x * (1 + gamma_g + gamma_m + gamma_p) + beta_g + beta_m + beta_p, all in fp32."""
        with torch.autocast(device_type=feature.device.type, enabled=False):
            x = feature.float()
            scale = shift = 0.0
            if e is not None:
                s, b = film.to_scale_shift(e.float()).chunk(2, dim=1)
                scale, shift = s[:, :, None, None], b[:, :, None, None]
            if e_map is not None:
                sb = conv(e_map.float())
                if sb.shape[-2:] != x.shape[-2:]:
                    sb = F.interpolate(sb, size=x.shape[-2:], mode="bilinear", align_corners=False)
                s, b = sb.chunk(2, dim=1)
                scale, shift = scale + s, shift + b
            s, b = photo_film(photo).chunk(2, dim=1)
            scale, shift = scale + s, shift + b
            return x * (1 + scale) + shift

    def forward(self, image, logits=None, condition_keep=None,
                return_degradation_features=False, return_condition=False, map_logits=None):
        image, height, width = self._pad_input(image)          # pads to a multiple of 8: latent = map cells
        photo = self._photo(image)                              # [B, 2, H, W] fp32, from the padded input
        (enc1, enc2, enc3), latent = self._encode_photo(image, photo)
        if return_degradation_features:
            return [enc1, enc2, enc3], latent

        with torch.autocast(device_type=image.device.type, enabled=False):  # condition path in fp32
            e, info = self._condition(None if logits is None else logits.float(), image.shape[0],
                                      image.device, condition_keep)
            e_map = self._map_condition(map_logits, condition_keep)
        if e_map is not None and e_map.shape[-2:] != latent.shape[-2:]:
            raise ValueError(f"map cells {tuple(e_map.shape[-2:])} != latent {tuple(latent.shape[-2:])}")
        mod, modp, dec, skip = self._modulate, self._modulate_px, self.decoder_film, self.skip_film
        mdec, mskip, pf = self.map_film_decoder, self.map_film_skip, self.photo_film

        latent = mod(self.middle_film, self.map_film_middle, latent, e, e_map)
        x = self.up4_3(latent)
        x = self.decoder_level3(self.reduce_chan_level3(torch.cat([x, mod(skip[0], mskip[0], enc3, e, e_map)], 1)))
        x = mod(dec[0], mdec[0], x, e, e_map)

        x = self.up3_2(x)
        x = self.decoder_level2(self.reduce_chan_level2(torch.cat([x, mod(skip[1], mskip[1], enc2, e, e_map)], 1)))
        x = mod(dec[1], mdec[1], x, e, e_map)

        x = self.up2_1(x)
        x = self.decoder_level1(torch.cat([x, modp(skip[2], mskip[2], enc1, e, e_map, pf[0], photo)], 1))
        x = modp(dec[2], mdec[2], x, e, e_map, pf[1], photo)
        x = modp(dec[3], mdec[3], self.refinement(x), e, e_map, pf[2], photo)

        if self.scale != 1:
            raise NotImplementedError("scale=1 restoration only")
        with torch.autocast(device_type=image.device.type, enabled=False):  # final residual in fp32
            output = (self.output(x.float()) + image)[..., :height, :width]
        return (output, info) if return_condition else output
