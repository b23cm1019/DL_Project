"""Severity head on DCPT's decoder feature tap, with a dense (spatial) ordinal output.

Input: the decoder-level outputs of the backbone for the DEGRADED image, fine -> coarse -- exactly the
features DCPT's classifier hooks, reversed:
  NAFNet    (hook "decoder")       64@H, 128@H/2, 256@H/4, 512@H/8
  Restormer (hook "decoder_level") 96@H,  96@H/2, 192@H/4            (level 1 before refinement)
Fusion follows DCPT's ``PromptIR_NoImg_DC``: start at the finest level, add each level with a
softmax-normalised learned mixing weight, ResNet bottleneck blocks (LayerNorm), and a transition
(1x1 conv + 2x2 max-pool) after EVERY level, including the last; DCPT's ``last_stage`` and global mean
then give the image prediction. The dense map is read at stride 8 (the condition grid):
  map_level="last"        map from the last level's fused feature, before its transition (NAFNet: H/8)
  map_level="after_down"  map from the output of the last transition (Restormer: H/4 -> H/8)
Outputs: map logits [B, T, bins, H/8, W/8] and image logits [B, T, bins].

``width=None, bottleneck_mult=2, last_stage=True`` is DCPT's exact head (+ the map branch).
``width=64, bottleneck_mult=1, last_stage=False`` is the slim head: every tap is first projected to
``width`` channels and the image logits come from the mean of the stride-8 map feature.
Bin 0 = absent, so presence = 1 - p(bin 0) at every location and for the image.

The same head also runs on ENCODER taps (``analysis_tap: encoder``, the cheaper variant): the encoder level
outputs + latent, fine -> coarse (Restormer: 48@H, 96@H/2, 192@H/4, 384@H/8 -> map_level="last").
"""
import torch
from torch import nn

from basicsr.archs.degrad_classify_arch import BottleneckBlock, ResNet
from basicsr.utils.registry import ARCH_REGISTRY


def tap_features(backbone, image, tap="decoder"):
    """Analysis features of `image`, fine -> coarse.
    decoder: DCPT's hook point (decoder-level outputs; Restormer level 1 before refinement).
    encoder: encoder-level outputs + latent/middle feature (no decoder computation)."""
    if tap == "decoder":
        return backbone(image, return_decoder_features=True)
    if tap == "encoder":
        encoder_features, latent = backbone(image, return_degradation_features=True)
        return list(encoder_features) + [latent]
    raise ValueError(f"analysis tap must be 'decoder' or 'encoder', got {tap!r}")


def _stage(dim, blocks, mult):
    return nn.Sequential(*ResNet.make_stage(BottleneckBlock, num_blocks=blocks, in_channels=dim,
                                            bottleneck_channels=int(dim * mult), out_channels=dim, norm="LN"))


def _transition(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.MaxPool2d(2, 2))


@ARCH_REGISTRY.register()
class DecoderTapSeverityHead(nn.Module):
    def __init__(self, feature_dims=(64, 128, 256, 512), width=64, bottleneck_mult=1.0, num_res_blocks=2,
                 last_stage=False, map_level="last", num_types=10, num_bins=4):
        super().__init__()
        if map_level not in ("last", "after_down"):
            raise ValueError(map_level)
        self.num_types, self.num_bins, self.map_level = num_types, num_bins, map_level
        dims = [width] * len(feature_dims) if width else list(feature_dims)
        self.proj = nn.ModuleList([nn.Conv2d(f, d, 1) if width else nn.Identity()
                                   for f, d in zip(feature_dims, dims)])
        self.blocks = nn.ModuleList([_stage(d, num_res_blocks, bottleneck_mult) for d in dims])
        # DCPT: a transition after every level; the last keeps the channel count and exists only when
        # something reads it (unused parameters would break DDP without find_unused_parameters)
        self.final_down = map_level == "after_down" or last_stage
        n_down = len(dims) if self.final_down else len(dims) - 1
        self.downs = nn.ModuleList([_transition(dims[i], dims[min(i + 1, len(dims) - 1)]) for i in range(n_down)])
        self.mixing_weights = nn.Parameter(torch.ones(len(dims)))
        out = num_types * num_bins
        self.map_head = nn.Conv2d(dims[-1], out, 1)
        self.last_stage = _stage(dims[-1], num_res_blocks, bottleneck_mult) if last_stage else None
        self.fc = nn.Linear(dims[-1], out)

    def forward(self, features):
        """features: list fine -> coarse. Returns (map_logits [B,T,K,h,w], image_logits [B,T,K])."""
        if len(features) != len(self.blocks):
            raise ValueError(f"expected {len(self.blocks)} decoder features, got {len(features)}")
        weights = self.mixing_weights.softmax(0)
        x = 0
        for i, (proj, block, feat) in enumerate(zip(self.proj, self.blocks, features)):
            x = block(x + weights[i] * proj(feat))
            if i < len(self.blocks) - 1:
                x = self.downs[i](x)
        after = self.downs[-1](x) if self.final_down else None
        map_feat = after if self.map_level == "after_down" else x
        b = map_feat.shape[0]
        map_logits = self.map_head(map_feat).view(b, self.num_types, self.num_bins, *map_feat.shape[-2:])
        pooled = (self.last_stage(after) if self.last_stage is not None else map_feat).mean(dim=(-1, -2))
        return map_logits, self.fc(pooled).view(b, self.num_types, self.num_bins)
