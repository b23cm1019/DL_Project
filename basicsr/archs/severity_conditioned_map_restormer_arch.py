"""S1 of the Plan B signal ablation: Plan B's Restormer plus a per-pixel term from the severity MAP.

  S0 = SeverityConditionedFullRestormer (unchanged Plan B Stage 3) fed the EncTap head's image-level logits.
  S1 = this class: S0's global path unchanged, plus, at each of the same 8 FiLM sites, a spatial term:
       map logits [B, T, K, h, w]  (full image at H/8 cells; in training the crop's window of the cached map)
       -> the SAME calibrator / projector / entropy gate / null embedding as the global path, per cell
       -> E [B, A, h, w]
       -> per-site 1x1 conv (A -> 2C, zero-init) -> bilinear to the site's resolution -> gamma_m, beta_m
       x <- x * (1 + gamma_g + gamma_m) + (beta_g + beta_m)
  The 1x1 convs are applied at cell resolution and their output is upsampled (bilinear interpolation and a 1x1
  conv commute), so the extra cost is negligible. All map convs start at zero: S1 at init == S0 at init == the
  Stage 2 restorer, and S1 - S0 isolates the location-resolved signal (same head, init and Stage 3 recipe).
  The KL term of the Stage 3 model stays on the global path (the calibrator it regularises is shared).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from basicsr.archs.severity_conditioned_full_restormer_arch import SeverityConditionedFullRestormer
from basicsr.utils.registry import ARCH_REGISTRY


def _zero_conv(cin, cout):
    conv = nn.Conv2d(cin, cout, 1)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


@ARCH_REGISTRY.register()
class SeverityConditionedMapRestormer(SeverityConditionedFullRestormer):
    def __init__(self, *args, adapter_dim=128, **kwargs):
        super().__init__(*args, adapter_dim=adapter_dim, **kwargs)
        dim = self.patch_embed.proj.out_channels
        # Module names start with "map_film" (a condition parameter group in SeverityFullFinetuneModel).
        self.map_film_middle = _zero_conv(adapter_dim, 2 * dim * 8)                       # latent
        self.map_film_decoder = nn.ModuleList([_zero_conv(adapter_dim, 2 * c)             # dec 3/2/1 + refinement
                                               for c in (dim * 4, dim * 2, dim * 2, dim * 2)])
        self.map_film_skip = nn.ModuleList([_zero_conv(adapter_dim, 2 * c)                # encoder skips 3/2/1
                                            for c in (dim * 4, dim * 2, dim)])

    def _map_condition(self, map_logits, condition_keep=None):
        """map logits [B, T, K, h, w] -> per-cell embedding [B, A, h, w] (Plan B's condition path, per cell)."""
        if self.condition_mode != "full" or map_logits is None:
            return None
        z = map_logits.float().permute(0, 3, 4, 1, 2)                                  # [B, h, w, T, K]
        p_hat, _ = self.calibrator(z / self.logit_temperatures, enabled=self.use_calibrator)
        embedding = self.condition_projector(p_hat.flatten(-2))                        # [B, h, w, A]
        null = self.condition_projector(self.null_logits.softmax(-1).flatten()[None])[0]
        weight = torch.ones_like(embedding[..., :1])
        if self.use_gate:
            entropy = -(p_hat.clamp_min(1e-8).log() * p_hat).sum(-1) / math.log(self.num_bins)   # [B, h, w, T]
            weight = weight * (1.0 - torch.sigmoid(self.gate_logit) * entropy.mean(-1, keepdim=True))
        if condition_keep is not None:
            weight = weight * condition_keep.view(-1, 1, 1, 1).to(weight.dtype)
        return (weight * embedding + (1.0 - weight) * null).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def _modulate(film, conv, feature, e, e_map):
        """x * (1 + gamma_g + gamma_m) + beta_g + beta_m, in fp32 even under bf16 autocast (as Plan B's FiLM)."""
        if e is None and e_map is None:
            return feature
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
            return x * (1 + scale) + shift

    def forward(self, image, logits=None, condition_keep=None,
                return_degradation_features=False, return_condition=False, map_logits=None):
        image, height, width = self._pad_input(image)          # pads to a multiple of 8: latent = map cells
        (enc1, enc2, enc3), latent = self._encode(image)
        if return_degradation_features:
            return [enc1, enc2, enc3], latent

        with torch.autocast(device_type=image.device.type, enabled=False):  # condition path in fp32
            e, info = self._condition(None if logits is None else logits.float(), image.shape[0],
                                      image.device, condition_keep)
            e_map = self._map_condition(map_logits, condition_keep)
        if e_map is not None and e_map.shape[-2:] != latent.shape[-2:]:
            raise ValueError(f"map cells {tuple(e_map.shape[-2:])} != latent {tuple(latent.shape[-2:])}")
        mod, dec, skip = self._modulate, self.decoder_film, self.skip_film
        mdec, mskip = self.map_film_decoder, self.map_film_skip

        latent = mod(self.middle_film, self.map_film_middle, latent, e, e_map)
        x = self.up4_3(latent)
        x = self.decoder_level3(self.reduce_chan_level3(torch.cat([x, mod(skip[0], mskip[0], enc3, e, e_map)], 1)))
        x = mod(dec[0], mdec[0], x, e, e_map)

        x = self.up3_2(x)
        x = self.decoder_level2(self.reduce_chan_level2(torch.cat([x, mod(skip[1], mskip[1], enc2, e, e_map)], 1)))
        x = mod(dec[1], mdec[1], x, e, e_map)

        x = self.up2_1(x)
        x = self.decoder_level1(torch.cat([x, mod(skip[2], mskip[2], enc1, e, e_map)], 1))
        x = mod(dec[2], mdec[2], x, e, e_map)
        x = mod(dec[3], mdec[3], self.refinement(x), e, e_map)

        if self.scale != 1:
            raise NotImplementedError("scale=1 restoration only")
        with torch.autocast(device_type=image.device.type, enabled=False):  # final residual in fp32
            output = (self.output(x.float()) + image)[..., :height, :width]
        return (output, info) if return_condition else output
