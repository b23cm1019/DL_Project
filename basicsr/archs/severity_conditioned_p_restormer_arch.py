"""Arm P of the Plan B signal ablation: S0 (Plan B Restormer + EncTap image-level logits) plus

  P1  colour_head=True    output colour head. A small MLP maps the condition embedding e and the per-channel mean /
                          std of the FULL degraded image to a per-image, per-channel gain and offset applied to the
                          restored output:  y_c = (1 + da_c) * x_c + db_c.  Its last layer starts at zero (P1 == S0
                          at init). In training the statistics come from the full image (dataset option
                          image_stats: true), never from the crop, so the head sees what it sees at test time.
  P2  scale_matched=True  scale-matched FiLM placement. The calibrated severities p_hat [B, T, K] are split by type:
                          image-wide types (global_types, default low + haze) and local types (all others). Each
                          FiLM site receives the embedding of only the types assigned to its scale:
                              latent (H/8), skip3 / dec3 (H/4)        -> image-wide types
                              skip2 / dec2 (H/2), refinement (H)       -> all types
                              skip1 / dec1 (H)                         -> local types
                          A type that is withheld from a site is set to "absent" (bin 0 = 1) before the shared
                          projector, so every site uses the same projector / gate / null as S0.
All new or re-routed modulations start at zero (Plan B FiLM is zero-initialised), so P1 and P2 at init equal S0 at
init (= the EncTap Stage 2 restorer). P1 - S0 isolates the colour head; P2 - S0 isolates the placement.
"""
import math

import torch
from torch import nn

from basicsr.archs.severity_conditioned_full_restormer_arch import SeverityConditionedFullRestormer
from basicsr.utils.registry import ARCH_REGISTRY

# FiLM sites of SeverityConditionedFullRestormer -> type group under scale_matched
SITE_GROUPS = {"middle": "global", "skip3": "global", "dec3": "global",
               "skip2": "all", "dec2": "all",
               "skip1": "local", "dec1": "local", "refinement": "all"}


def image_colour_stats(image):
    """[B, 3, H, W] in [0, 1] -> [B, 6]: per-channel mean, then per-channel (population) std."""
    flat = image.float().flatten(2)
    return torch.cat([flat.mean(-1), flat.std(-1, unbiased=False)], dim=1)


@ARCH_REGISTRY.register()
class SeverityConditionedPRestormer(SeverityConditionedFullRestormer):
    def __init__(self, *args, adapter_dim=128, colour_head=False, colour_hidden=64,
                 scale_matched=False, global_types=(0, 1), **kwargs):
        super().__init__(*args, adapter_dim=adapter_dim, **kwargs)
        self.scale_matched = bool(scale_matched)
        mask = torch.zeros(self.num_types, dtype=torch.bool)
        mask[list(global_types)] = True
        self.register_buffer("global_type_mask", mask, persistent=False)
        self.colour_head = None
        if colour_head:
            # module name starts with "colour_head": condition parameter group in SeverityFullFinetuneModel
            self.colour_head = nn.Sequential(nn.Linear(adapter_dim + 6, colour_hidden), nn.GELU(),
                                             nn.Linear(colour_hidden, 6))
            nn.init.zeros_(self.colour_head[-1].weight)
            nn.init.zeros_(self.colour_head[-1].bias)

    # --------------------------------------------------------------- condition
    def _embed(self, p_hat, weight, null):
        return weight * self.condition_projector(p_hat.flatten(1)) + (1.0 - weight) * null

    def _conditions(self, logits, batch, device, condition_keep):
        """S0's condition e (and info), plus the per-group embeddings when scale_matched."""
        e, info = self._condition(logits, batch, device, condition_keep)
        if not self.scale_matched or e is None or info["p_hat"] is None:
            return e, info, {"all": e, "global": e, "local": e}
        p_hat = info["p_hat"]
        null = self.condition_projector(self.null_logits.softmax(-1).flatten()[None]).expand(batch, -1)
        weight = torch.ones(batch, 1, device=device, dtype=e.dtype)
        if info["gate"] is not None:
            weight = weight * info["gate"]
        if condition_keep is not None:
            weight = weight * condition_keep.view(-1, 1).to(weight.dtype)
        absent = torch.zeros_like(p_hat)
        absent[..., 0] = 1.0
        keep_global = self.global_type_mask.view(1, -1, 1)
        groups = {"all": e,
                  "global": self._embed(torch.where(keep_global, p_hat, absent), weight, null),
                  "local": self._embed(torch.where(keep_global, absent, p_hat), weight, null)}
        return e, info, groups

    # --------------------------------------------------------------- forward
    def forward(self, image, logits=None, condition_keep=None,
                return_degradation_features=False, return_condition=False, image_stats=None):
        if self.colour_head is not None and image_stats is None:
            if self.training:
                raise ValueError("colour_head needs FULL-image statistics in training: set image_stats: true "
                                 "in the dataset options (crop statistics would not match test time)")
            image_stats = image_colour_stats(image)        # inference on the whole image
        image, height, width = self._pad_input(image)
        (enc1, enc2, enc3), latent = self._encode(image)
        if return_degradation_features:
            return [enc1, enc2, enc3], latent

        with torch.autocast(device_type=image.device.type, enabled=False):  # condition path in fp32
            e, info, groups = self._conditions(None if logits is None else logits.float(), image.shape[0],
                                               image.device, condition_keep)
        g = {site: groups[group] for site, group in SITE_GROUPS.items()}
        film, dec, skip = self._film, self.decoder_film, self.skip_film

        latent = film(self.middle_film, latent, g["middle"])
        x = self.up4_3(latent)
        x = self.decoder_level3(self.reduce_chan_level3(torch.cat([x, film(skip[0], enc3, g["skip3"])], 1)))
        x = film(dec[0], x, g["dec3"])

        x = self.up3_2(x)
        x = self.decoder_level2(self.reduce_chan_level2(torch.cat([x, film(skip[1], enc2, g["skip2"])], 1)))
        x = film(dec[1], x, g["dec2"])

        x = self.up2_1(x)
        x = self.decoder_level1(torch.cat([x, film(skip[2], enc1, g["skip1"])], 1))
        x = film(dec[2], x, g["dec1"])
        x = film(dec[3], self.refinement(x), g["refinement"])

        if self.scale != 1:
            raise NotImplementedError("scale=1 restoration only")
        with torch.autocast(device_type=image.device.type, enabled=False):  # output (+ colour head) in fp32
            output = (self.output(x.float()) + image)[..., :height, :width]
            if self.colour_head is not None and e is not None:
                gain, offset = self.colour_head(torch.cat([e.float(), image_stats.float()], 1)).chunk(2, dim=1)
                output = output * (1.0 + gain[:, :, None, None]) + offset[:, :, None, None]
        return (output, info) if return_condition else output
