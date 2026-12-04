"""Stage 3 restorers for Sev10D, conditioned on the frozen analysis copy's severity MAP.

Inputs besides the image (both cached from the FULL image; the map is cropped together with the image):
  cond_map    [B, 29, H/8, W/8]  presence-weighted severity p(bin 1..3) for the 9 ordinal types,
                                 presence for mosaic (28 ch) + normalised entropy (1 ch)
  cond_global [B, 28]            the same 28 values from the image-level prediction
Condition path (no calibrator / gate / null condition):
  Z = cond_encoder(cond_map) + global_encoder(cond_global)        (condition="spatial")
  Z = global_encoder(cond_global) as a 1x1 map                    (condition="global" -> global FiLM)
Modulation at the middle/latent block and after every decoder stage:
  SFT    x <- x * (1 + gamma(Z)) + beta(Z)                       per pixel ("how much")
  MoE    x <- x + sum_k r_k(Z) * Expert_k(x)                     per pixel ("which operation"), decoder stages
         experts="flat": r = softmax over K;  experts="hier": r_(c,f) = p(c | Z) * p(f | c, Z)
         router="uniform" fixes r = 1/K (capacity control); router_source="global" routes per image
All SFT layers and every expert's output projection are zero-initialised, so the initial network
reproduces the Stage-2 backbone exactly. The condition path and SFT run in fp32 under bf16 autocast.
Sites:  NAFNet    middle(16W) | decoder 8W, 4W, 2W, W              (W = width)
        Restormer latent(8d)  | decoder_level3 4d, level2 2d, level1 2d, refinement 2d   (d = dim)
"""
import torch
import torch.nn.functional as F
from torch import nn

from basicsr.archs.arch_util import Local_Base
from basicsr.archs.feature_tap_restormer_arch import FeatureTapRestormer
from basicsr.archs.nafnet_arch import NAFNetBaseline
from basicsr.utils.registry import ARCH_REGISTRY


def _zero(conv):
    nn.init.zeros_(conv.weight)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)
    return conv


class PackedExperts(nn.Module):
    """K residual experts (1x1 down -> 3x3 depthwise -> GELU -> 1x1 up) packed into one conv set:
    expert k owns hidden channels [k*h, (k+1)*h); the router weight scales its group before the shared
    up-projection, which equals sum_k r_k * Up_k(GELU(DW_k(Down_k x))). Cost = one adapter of width K*h."""

    def __init__(self, channels, num_experts, hidden_mult=1.0):
        super().__init__()
        self.k = num_experts
        self.h = max(1, int(round(channels * hidden_mult / num_experts)))
        width = self.k * self.h
        self.down = nn.Conv2d(channels, width, 1)
        self.dw = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.up = _zero(nn.Conv2d(width, channels, 1))

    def forward(self, x, weights):
        z = F.gelu(self.dw(self.down(x)))
        b, _, h, w = z.shape
        z = (z.view(b, self.k, self.h, h, w) * weights.to(z.dtype)[:, :, None]).view(b, self.k * self.h, h, w)
        return x + self.up(z)


class _SpatialCondition(nn.Module):
    """Condition encoder + SFT + routed experts, shared by the NAFNet and Restormer restorers."""

    def _build_condition(self, sft_channels, expert_channels, cond_channels, global_dim, embed_dim, condition,
                         experts, num_coarse, num_fine, num_experts, router, router_source, expert_hidden_mult):
        if condition not in ("global", "spatial"):
            raise ValueError(condition)
        if experts not in ("none", "flat", "hier") or router not in ("learned", "uniform") \
                or router_source not in ("map", "global"):
            raise ValueError("bad expert/router option")
        self.condition, self.experts_mode = condition, experts
        self.router_mode, self.router_source = router, router_source
        self.num_coarse, self.num_fine = num_coarse, num_fine
        self.num_experts = num_coarse * num_fine if experts == "hier" else num_experts
        d = embed_dim
        self.global_encoder = nn.Sequential(nn.Linear(global_dim, d), nn.GELU(), nn.Linear(d, d))
        self.cond_encoder = (nn.Sequential(nn.Conv2d(cond_channels, d, 1), nn.GELU(),
                                           nn.Conv2d(d, d, 3, padding=1), nn.GELU(),
                                           nn.Conv2d(d, d, 3, padding=1))
                             if condition == "spatial" else None)
        self.sft = nn.ModuleList([_zero(nn.Conv2d(d, 2 * c, 1)) for c in sft_channels])
        if experts != "none":
            self.experts = nn.ModuleList([PackedExperts(c, self.num_experts, expert_hidden_mult)
                                          for c in expert_channels])
            logits = num_coarse + num_coarse * num_fine if experts == "hier" else self.num_experts
            self.routers = (nn.ModuleList([nn.Conv2d(d, logits, 1) for _ in expert_channels])
                            if router == "learned" else None)
        else:
            self.experts, self.routers = None, None

    def _embed(self, cond_map, cond_global, map_size):
        with torch.autocast(device_type=cond_global.device.type, enabled=False):
            g = self.global_encoder(cond_global.float())[:, :, None, None]
            if self.condition == "global":
                return g, g
            cond_map = F.pad(cond_map.float(), (0, map_size[1] - cond_map.shape[-1], 0, map_size[0] - cond_map.shape[-2]),
                             mode="replicate")
            return self.cond_encoder(cond_map) + g, g

    @staticmethod
    def _resize(z, size):
        if z.shape[-2:] == (1, 1) or z.shape[-2:] == tuple(size):
            return z
        if z.shape[-2] >= size[0]:
            return F.adaptive_avg_pool2d(z, size)
        return F.interpolate(z, size=size, mode="bilinear", align_corners=False)

    def _modulate(self, site, x, z):
        """SFT at `site` (fp32)."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            gamma, beta = self.sft[site](self._resize(z, x.shape[-2:])).chunk(2, dim=1)
            return (x.float() * (1 + gamma) + beta).to(x.dtype)

    def _expert(self, stage, x, z, z_global):
        """Routed experts at decoder `stage`; returns (x, load-balance term)."""
        if self.experts is None:
            return x, None
        if self.router_mode == "uniform":
            weights, balance = x.new_full((x.shape[0], self.num_experts, 1, 1), 1.0 / self.num_experts), None
        else:
            source = self._resize(z, x.shape[-2:]) if self.router_source == "map" else z_global
            with torch.autocast(device_type=x.device.type, enabled=False):
                weights, balance = self._route(self.routers[stage](source.float()))
        return self.experts[stage](x, weights), balance

    def _route(self, logits):
        if self.experts_mode == "flat":
            r = logits.softmax(1)
            return r, self._balance(r)
        c, f = logits.split([self.num_coarse, self.num_coarse * self.num_fine], dim=1)
        pc = c.softmax(1)
        pf = f.view(f.shape[0], self.num_coarse, self.num_fine, *f.shape[-2:]).softmax(2)
        r = (pc[:, :, None] * pf).flatten(1, 2)
        return r, 0.5 * (self._balance(pc) + self._balance(r))

    @staticmethod
    def _balance(r):
        """Switch-Transformer load balance: K * sum_k f_k * P_k over all positions (1 = perfectly balanced)."""
        k = r.shape[1]
        flat = r.transpose(0, 1).flatten(1)                       # [K, N]
        frac = F.one_hot(flat.argmax(0), k).float().mean(0)
        return k * (frac * flat.mean(1)).sum()

    @staticmethod
    def _aux(balance, ref):
        terms = [b for b in balance if b is not None]
        return {"balance": torch.stack(terms).mean() if terms else ref.new_zeros((), dtype=torch.float32)}


_COND_DEFAULTS = dict(cond_channels=29, global_dim=28, embed_dim=64, condition="spatial", experts="none",
                      num_coarse=4, num_fine=2, num_experts=8, router="learned", router_source="map",
                      expert_hidden_mult=1.0)


def _split_kwargs(kwargs):
    cond = {k: kwargs.pop(k, v) for k, v in _COND_DEFAULTS.items()}
    return cond, kwargs


@ARCH_REGISTRY.register()
class SpatialConditionedNAFNet(Local_Base, NAFNetBaseline, _SpatialCondition):
    def __init__(self, *args, train_size=(1, 3, 128, 128), fast_imp=False, **kwargs):
        cond, kwargs = _split_kwargs(kwargs)
        Local_Base.__init__(self)
        NAFNetBaseline.__init__(self, *args, prompt_dim=0, **kwargs)
        width, levels = self.intro.out_channels, len(self.encoders)
        decoder_channels = [width * 2 ** lvl for lvl in reversed(range(levels))]       # 8W, 4W, 2W, W
        self._build_condition([width * 2 ** levels] + decoder_channels, decoder_channels, **cond)
        _, _, height, width_px = train_size
        self.eval()
        with torch.no_grad():
            self.convert(base_size=(int(height * 1.5), int(width_px * 1.5)), train_size=train_size, fast_imp=fast_imp)
        self.train()

    def forward(self, image, cond_map=None, cond_global=None, return_aux=False):
        height, width = image.shape[-2:]
        multiple = 2 ** len(self.encoders)
        pad_h, pad_w = (-height) % multiple, (-width) % multiple
        if pad_h or pad_w:
            image = F.pad(image, (0, pad_w, 0, pad_h), mode="reflect")
        conditioned = cond_global is not None
        if conditioned:
            z, z_global = self._embed(cond_map, cond_global, (image.shape[-2] // 8, image.shape[-1] // 8))
        x = self.intro(image)
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            skips.append(x)
            x = down(x)
        x = self.middle_blks(x)
        balance = []
        if conditioned:
            x = self._modulate(0, x, z)
        for i, (up, skip) in enumerate(zip(self.ups, reversed(skips))):
            x = getattr(self, f"decoder{i}")(up(x) + skip)
            if conditioned:
                x = self._modulate(i + 1, x, z)
                x, b = self._expert(i, x, z, z_global)
                balance.append(b)
        output = (self.ending(x) + image)[..., :height, :width]
        return (output, self._aux(balance, output)) if return_aux else output


@ARCH_REGISTRY.register()
class SpatialConditionedRestormer(FeatureTapRestormer, _SpatialCondition):
    def __init__(self, *args, **kwargs):
        cond, kwargs = _split_kwargs(kwargs)
        FeatureTapRestormer.__init__(self, *args, **kwargs)
        if self.dual_pixel_task or self.scale != 1:
            raise NotImplementedError("scale=1, single-image restoration only")
        d = self.patch_embed.proj.out_channels
        decoder_channels = [4 * d, 2 * d, 2 * d, 2 * d]        # level3, level2, level1, refinement
        self._build_condition([8 * d] + decoder_channels, decoder_channels, **cond)

    def forward(self, image, cond_map=None, cond_global=None, return_aux=False):
        image, height, width = self._pad_input(image)
        conditioned = cond_global is not None
        if conditioned:
            z, z_global = self._embed(cond_map, cond_global, (image.shape[-2] // 8, image.shape[-1] // 8))
        (e1, e2, e3), latent = self._encode(image)
        balance = []

        def stage(site, x):
            if not conditioned:
                return x
            x = self._modulate(site, x, z)
            x, b = self._expert(site - 1, x, z, z_global)
            balance.append(b)
            return x

        if conditioned:
            latent = self._modulate(0, latent, z)
        x = stage(1, self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(latent), e3], 1))))
        x = stage(2, self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(x), e2], 1))))
        x = stage(3, self.decoder_level1(torch.cat([self.up2_1(x), e1], 1)))
        x = stage(4, self.refinement(x))
        with torch.autocast(device_type=image.device.type, enabled=False):     # final residual in fp32
            output = (self.output(x.float()) + image.float())[..., :height, :width]
        return (output, self._aux(balance, output)) if return_aux else output
