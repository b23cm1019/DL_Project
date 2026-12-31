"""One CDD-11 evaluator for every model (official test: 11 settings x 200 images).

Protocol (same as the DCPT reproduction's SRModel): full image, reflect-pad to a
multiple of 16, RGB, crop_border 0, uint8-rounded PSNR / SSIM.

Modes
  dcpt    plain NAFNet (TLC), e.g. DCPT_NAFNet_CDD11_Finetune_750k checkpoints
  frozen  old Stage 3 / Stage 3a (FrozenFeatureConditionedNAFNet; condition from its own frozen trunk)
  full    new Stage 3b (SeverityConditionedFullNAFNet; condition from the frozen analysis copy)

Ablation flags for --mode full: --shuffle_condition, --no_calibrator, --no_gate, --constant_condition.
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from basicsr.archs.feature_severity_extractor_arch import FeatureSeverityExtractor  # noqa: E402
from basicsr.archs.frozen_feature_conditioned_nafnet_arch import FrozenFeatureConditionedNAFNet  # noqa: E402
from basicsr.archs.nafnet_arch import NAFNet  # noqa: E402
from basicsr.archs.severity_conditioned_full_nafnet_arch import SeverityConditionedFullNAFNet  # noqa: E402
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim  # noqa: E402
from basicsr.utils.severity_full_analysis import (  # noqa: E402
    CDD11_SETTINGS, EXTRACTOR_ARGS, NAFNET_ARGS, RESTORMER_ARGS, STAGE2_DIR, AnalysisCopy, cdd11_test_records,
    load_state, read_rgb_tensor, remap,
)

TRIPLES = {"low_haze_rain": "L+H+R", "low_haze_snow": "L+H+S"}


def pad16(image):
    h, w = image.shape[-2:]
    ph, pw = (-h) % 16, (-w) % 16
    return (F.pad(image, (0, pw, 0, ph), mode="reflect") if ph or pw else image), h, w


def _ramp(n, overlap, device):
    """1-D tile weight: cosine ramp (0 -> 1) over `overlap` px at both ends, 1 inside; never exactly 0."""
    w = torch.ones(n, device=device)
    r = min(overlap, n // 2)
    if r > 0:
        up = 0.5 - 0.5 * torch.cos(torch.pi * (torch.arange(r, device=device) + 0.5) / r)
        w[:r], w[n - r:] = up, up.flip(0)
    return w


def tiled(fn, image, tile, overlap, batch=8, blend="mean"):
    """Run fn on overlapping tile x tile windows (last window flush with the border) and merge the overlaps:
    blend=mean  plain average (weight 1 per tile; a tile's contribution starts abruptly -> faint seams possible)
    blend=hann  cosine-ramped weights over the overlap (seam-free: each tile fades out where the next fades in)
    Crop-size diagnostic: the restorer then sees inputs closer to its 128-px training crops."""
    _, _, h, w = image.shape
    th, tw = min(tile, h), min(tile, w)
    stride = max(1, tile - overlap)
    ys = sorted(set(list(range(0, h - th, stride)) + [h - th]))
    xs = sorted(set(list(range(0, w - tw, stride)) + [w - tw]))
    coords = [(y, x) for y in ys for x in xs]
    if blend == "hann":
        weight = (_ramp(th, overlap, image.device)[:, None] * _ramp(tw, overlap, image.device)[None])[None, None]
    else:
        weight = torch.ones(1, 1, th, tw, device=image.device)
    out, cnt = torch.zeros_like(image), torch.zeros_like(image[:, :1])
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        res = fn(torch.cat([image[..., y:y + th, x:x + tw] for y, x in chunk]))
        for k, (y, x) in enumerate(chunk):
            out[..., y:y + th, x:x + tw] += res[k:k + 1] * weight
            cnt[..., y:y + th, x:x + tw] += weight
    return out / cnt


BANDS = (("dc", 0.0, 0.0), ("low", 0.0, 1 / 32), ("mid", 1 / 32, 1 / 8), ("high", 1 / 8, 1.0))


def error_bands(output, gt):
    """Where is the error? output / gt [1, 3, H, W] in [0, 1] (output already clamped). Returns per-image MSE split
    by spatial frequency of the error (Parseval, so the bands sum to the MSE):
      dc    per-channel mean offset (a global colour / brightness shift)
      low   periods > 32 px (tone, haze veil, smooth shading)
      mid   periods 8-32 px (structures, streak bands)
      high  periods < 8 px (texture, edges, noise, thin streaks)
    plus mse_after_affine: MSE left after the best per-image, per-channel affine colour fit of the output to the GT
    (the most any global colour / tone correction could remove)."""
    e = (output - gt)[0].double()
    h, w = e.shape[-2:]
    power = torch.fft.fft2(e, norm="ortho").abs() ** 2                       # sums to sum(e^2) per channel
    r = torch.sqrt(torch.fft.fftfreq(h, device=e.device, dtype=torch.float64)[:, None] ** 2
                   + torch.fft.fftfreq(w, device=e.device, dtype=torch.float64)[None] ** 2)
    n = e.numel()
    rec = {"mse": float((e * e).sum() / n)}
    for name, lo, hi in BANDS:
        mask = (r == 0) if name == "dc" else (r > lo) & (r < hi) if name == "low" else (r >= lo) & (r < hi) \
            if name == "mid" else r >= lo
        rec[f"mse_{name}"] = float(power[:, mask].sum() / n)
    o, g = output[0].double().reshape(3, -1), gt[0].double().reshape(3, -1)
    om, gm = o.mean(1, keepdim=True), g.mean(1, keepdim=True)
    a = ((o - om) * (g - gm)).sum(1, keepdim=True) / ((o - om) ** 2).sum(1, keepdim=True).clamp_min(1e-12)
    rec["mse_after_affine"] = float(((a * (o - om) + gm - g) ** 2).mean())
    return rec


BRIGHTNESS_BANDS = ("dark", "midtone", "bright")   # not "mid": mse_mid is an error_bands key


def brightness_bands(output, gt, lq):
    """Where in brightness is the error? output / gt / lq [1, 3, H, W] in [0, 1] (output already uint8-rounded).
    Pixels are split into the darkest / middle / brightest THIRD of the image by the DEGRADED INPUT's local
    illumination (arm PH's L map: 15 x 15 box mean of max RGB, photometric_maps), by rank, so each band has exactly
    a third of the pixels. The split depends on the test image only, so every model (and every --passes pass) is
    scored on the same pixels and band metrics pair per image. Per band:
      psnr_<band>      PSNR on the band's pixels (all 3 channels, as calculate_psnr)
      illum_<band>     mean input illumination L of the band (how dark it is)
      mse_<band>, mse_high_<band>   squared error and its part at periods < 8 px (spatial frequency >= 1/8, the
                       'high' band of error_bands): the error is high-passed over the whole image (FFT), then
                       its energy is summed over the band's pixels."""
    from basicsr.archs.severity_conditioned_photometric_restormer_arch import photometric_maps
    illum = photometric_maps(lq)[0, 0].flatten()
    n = illum.numel()
    label = torch.empty(n, dtype=torch.long, device=illum.device)
    label[torch.argsort(illum, stable=True)] = torch.arange(n, device=illum.device) * 3 // n
    e = (output - gt)[0].double()                                              # [3, H, W]
    h, w = e.shape[-2:]
    r = torch.sqrt(torch.fft.fftfreq(h, device=e.device, dtype=torch.float64)[:, None] ** 2
                   + torch.fft.fftfreq(w, device=e.device, dtype=torch.float64)[None] ** 2)
    e_high = torch.fft.ifft2(torch.fft.fft2(e) * (r >= BANDS[-1][1]), s=(h, w)).real
    sq, sq_high = (e * e).sum(0).flatten(), (e_high * e_high).sum(0).flatten()  # summed over channels, per pixel
    rec = {}
    for index, name in enumerate(BRIGHTNESS_BANDS):
        sel = label == index
        count = 3 * int(sel.sum())
        mse = float(sq[sel].sum() / count)
        rec[f"psnr_{name}"] = float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))
        rec[f"illum_{name}"] = float(illum[sel].mean())
        rec[f"mse_{name}"] = mse
        rec[f"mse_high_{name}"] = float(sq_high[sel].sum() / count)
    return rec


def region_psnr(output, gt, row, min_pixels=1000):
    """PSNR (uint8-rounded, as calculate_psnr) on the A side / B side / soft boundary of a composite's mask.
    output, gt: [1, 3, H, W] in [0, 1]; row['mask_path']: uint8 mask, 255 = A. Rows without a mask give {}."""
    if "mask_path" not in row:
        return {}
    import cv2
    m = cv2.imread(remap(row["mask_path"]), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    o = np.round(np.clip(output[0], 0, 1) * 255).astype(np.float64)
    g = np.round(np.clip(gt[0], 0, 1) * 255).astype(np.float64)
    sq = ((o - g) ** 2).mean(0)                                  # [H, W]
    if sq.shape != m.shape:
        raise ValueError(f"{row['id']}: mask {m.shape} != image {sq.shape}")
    rec = {}
    for name, sel in (("psnr_a", m >= 0.95), ("psnr_b", m <= 0.05), ("psnr_edge", (m > 0.05) & (m < 0.95))):
        if sel.sum() < min_pixels:
            rec[name] = None
        else:
            mse = sq[sel].mean()
            rec[name] = float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))
    return rec


def manifest_records(path):
    """Evaluation on any paired set: jsonl rows {id, setting (= group), lq_path, gt_path}."""
    return [json.loads(line) for line in open(remap(path)) if line.strip()]


def aio_pair(row):
    """3D / 5D benchmark protocol (sev10d/aio.py): GT and input centre-cropped to a multiple of 16; denoising rows
    get their fixed uint8 noise draw after the crop. Returns (lq, gt), HxWx3 float32 in [0, 1]."""
    from sev10d import aio
    gt = aio.center_crop_base(read_rgb_tensor(row["gt_path"]).numpy().transpose(1, 2, 0))
    if aio.is_online(row):
        return aio.add_noise(gt, aio.sigma_of(row), aio.seed_of(row)), gt
    return aio.center_crop_base(read_rgb_tensor(row["lq_path"]).numpy().transpose(1, 2, 0)), gt


def aio_metrics(output, gt):
    """PSNR / SSIM as PromptIR / AdaIR compute_psnr_ssim: scikit-image on the clamped, UNROUNDED RGB output,
    data_range 1, default 7x7 uniform SSIM window. output, gt: [1, 3, H, W] numpy in [0, 1]."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    o, g = output[0].transpose(1, 2, 0), gt[0].transpose(1, 2, 0)
    return (float(peak_signal_noise_ratio(g, o, data_range=1)),
            float(structural_similarity(g, o, data_range=1, channel_axis=-1)))


def allweather_metrics(output, gt):
    """All-Weather protocol (TransWeather / WeatherDiff / Histoformer tables), exactly Histoformer's
    Allweather/compute_psnr.py on its saved predictions: output written as uint8 PNG (img_as_ubyte = rint), both images
    read with cv2 (BGR) as float32 / 255, its MATLAB-style rgb2ycbcr 'Y' applied to that BGR array (their channel order
    is kept on purpose), scikit-image PSNR (data_range 1) and SSIM (win_size 11, data_range 1) on the single channel; no
    border crop. output, gt: [1, 3, H, W] RGB numpy in [0, 1] (gt is already uint8 / 255)."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    coeff = np.array([65.481, 128.553, 24.966]) / 255.0

    def y(rgb):   # uint8 image as their readim gives it (float32 / 255), then rgb2ycbcr(only_y) on the BGR array
        u8 = np.rint(np.clip(rgb[0].transpose(1, 2, 0), 0, 1) * 255.0).astype(np.uint8)[..., ::-1]
        bgr = u8.astype(np.float32) / 255.
        return ((bgr.astype(np.float64) * 255.0 @ coeff + 16.0) / 255.0).astype(np.float32)
    o, g = y(output), y(gt)
    return (float(peak_signal_noise_ratio(g, o, data_range=1)),
            float(structural_similarity(g, o, win_size=11, data_range=1)))


def onerestore_metrics(output, gt):
    """PSNR / SSIM exactly as OneRestore img_file/cal_psnr_ssim.py: the output saved as uint8 (rounded), both images
    as float64 / 255, scikit-image PSNR (data_range 1) and SSIM (7x7 uniform window, per channel, data_range 1).
    Channel order (their cv2 BGR vs our RGB) does not change the per-channel mean. output, gt: [1, 3, H, W] in [0, 1]."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    o = np.round(output[0].transpose(1, 2, 0).astype(np.float64) * 255) / 255
    g = np.round(gt[0].transpose(1, 2, 0).astype(np.float64) * 255) / 255
    return (float(peak_signal_noise_ratio(g, o, data_range=1.0)),
            float(structural_similarity(g, o, win_size=min(7, g.shape[0], g.shape[1]), channel_axis=-1,
                                        data_range=1.0)))


def count(module):
    return sum(p.numel() for p in module.parameters()) / 1e6


def build(args, device):
    key = args.param_key
    if args.mode == "dcpt":
        net = NAFNet(**NAFNET_ARGS)
        net.load_state_dict(load_state(args.ckpt, key), strict=True)
        net = net.to(device).eval()

        def run(image, row):
            padded, h, w = pad16(image)
            return net(padded)[..., :h, :w]
        return run, {"restorer_M": count(net), "analysis_M": 0.0}

    if args.mode == "frozen":
        net = FrozenFeatureConditionedNAFNet(condition_dim=16, adapter_dim=128, **NAFNET_ARGS)
        net.load_state_dict(load_state(args.ckpt, "params"), strict=True)
        extractor = FeatureSeverityExtractor(**EXTRACTOR_ARGS)
        extractor.load_state_dict(load_state(args.extractor), strict=True)
        net, extractor = net.to(device).eval(), extractor.to(device).eval()

        def run(image, row):
            enc, mid = net(image, return_degradation_features=True)
            condition = extractor(enc, mid).softmax(-1).flatten(1)
            return net(image, condition)
        return run, {"restorer_M": count(net), "analysis_M": count(extractor)}

    full_kwargs = dict(
        adapter_dim=128,
        condition_mode="none" if args.no_condition else ("constant" if args.constant_condition else "full"),
        use_gate=not args.no_gate, use_calibrator=not args.no_calibrator,
        logit_temperatures=args.temperatures, num_types=args.num_types,
    )
    if args.temperatures is not None and len(args.temperatures) != args.num_types:
        raise ValueError(f"--temperatures needs {args.num_types} values")
    if args.map and (args.backbone != "restormer" or not args.analysis_config):
        raise ValueError("--map needs --backbone restormer and --analysis_config (a map head)")
    p_arm = args.colour_head or args.scale_matched
    if p_arm and (args.backbone != "restormer" or args.map):
        raise ValueError("--colour_head / --scale_matched (arm P) need --backbone restormer and no --map")
    if args.photometric and not args.map:
        raise ValueError("--photometric (arm PH) needs --map")
    if args.rhead and not (args.analysis_config and args.map):
        raise ValueError("--rhead (arm R-head) needs --analysis_config and --map")
    if args.type_only and not args.analysis_config:
        raise ValueError("--type_only needs --analysis_config (Sev10D map-head analysis)")
    if args.no_condition and args.constant_condition:
        raise ValueError("--no_condition and --constant_condition are exclusive")
    if args.photo_mode != "full" and not args.photometric:
        raise ValueError("--photo_mode needs --photometric")
    if args.photometric:
        from basicsr.archs.severity_conditioned_photometric_restormer_arch import (
            SeverityConditionedPhotometricRestormer)
        net = SeverityConditionedPhotometricRestormer(**RESTORMER_ARGS, **full_kwargs)
        if args.photo_mode == "flat":   # diagnostic: each photometric map replaced by its image mean (no layout)
            photo = net._photo
            net._photo = lambda image: photo(image).mean((2, 3), keepdim=True).expand(-1, -1, *image.shape[-2:])
    elif args.map:
        from basicsr.archs.severity_conditioned_map_restormer_arch import SeverityConditionedMapRestormer
        net = SeverityConditionedMapRestormer(**RESTORMER_ARGS, **full_kwargs)
    elif p_arm:
        from basicsr.archs.severity_conditioned_p_restormer_arch import SeverityConditionedPRestormer
        net = SeverityConditionedPRestormer(**RESTORMER_ARGS, **full_kwargs, colour_head=args.colour_head,
                                            scale_matched=args.scale_matched)
    elif args.backbone == "restormer":
        from basicsr.archs.severity_conditioned_full_restormer_arch import SeverityConditionedFullRestormer
        net = SeverityConditionedFullRestormer(**RESTORMER_ARGS, **full_kwargs)
    else:
        net = SeverityConditionedFullNAFNet(**NAFNET_ARGS, **full_kwargs)
    missing, unexpected = net.load_state_dict(load_state(args.ckpt, key), strict=False)
    if missing or unexpected:
        if p_arm or args.photometric:   # a wrong P / PH flag would silently drop modules: refuse
            raise ValueError(f"checkpoint does not match the P flags: missing={missing} unexpected={unexpected}")
        print(f"[WARN] missing={missing} unexpected={unexpected}")
    if args.rhead:
        # Arm R-head: the same frozen trunk + Stage-2 head, plus the trained head copy, routed (types of the
        # Stage-2 head, severity / map of present types from the trained head): basicsr/models/severity_rhead_model.py
        from basicsr.models.severity_rhead_model import RoutedAnalysis
        analysis = RoutedAnalysis(args.analysis_config, args.generator, args.extractor, args.rhead)
    elif args.analysis_config:
        # Sev10D map-head analysis copy (S0 / S1 of the signal ablation): returns (map logits, image logits)
        sys.path.insert(0, str(Path(__file__).resolve().parent / "sev10d"))
        from cache_conditions import AnalysisCopy as MapAnalysisCopy
        analysis = MapAnalysisCopy(args.analysis_config, args.generator, args.extractor)
    else:
        analysis = AnalysisCopy(args.generator, args.extractor, backbone=args.backbone, num_types=args.num_types)
    net, analysis = net.to(device).eval(), analysis.to(device)
    shuffled = {}
    if args.shuffle_condition:
        # Each image receives the analysis logits of a random image from a *different* setting.
        records = cdd11_test_records(args.test_root)
        rng = random.Random(0)
        for row in records:
            donor = rng.choice([r for r in records[::50] if r["setting"] != row["setting"]])
            shuffled[row["id"]] = donor["lq_path"]

    if args.tile and args.map:
        raise ValueError("--tile is not supported with --map")
    if args.map_mode != "full":
        if not args.map:
            raise ValueError("--map_mode needs --map")
        if args.map_mode in ("flat", "shuffle"):
            # the per-cell embedding E [B, A, h, w] (after calibrator/projector/gate), before the map FiLM convs:
            #   flat    -> every cell gets the mean over the image's cells (same global content, no layout)
            #   shuffle -> cells permuted with a fixed seed (same cell values, wrong layout)
            map_condition = net._map_condition

            def edited_map_condition(map_logits, condition_keep=None):
                e_map = map_condition(map_logits, condition_keep)
                if e_map is None:
                    return None
                b, a, h, w = e_map.shape
                if args.map_mode == "flat":
                    return e_map.mean((2, 3), keepdim=True).expand(b, a, h, w).contiguous()
                order = torch.randperm(h * w, generator=torch.Generator().manual_seed(0)).to(e_map.device)
                return e_map.flatten(2)[:, :, order].view(b, a, h, w)
            net._map_condition = edited_map_condition

    def run(image, row):
        source = image
        if args.shuffle_condition:
            source = read_rgb_tensor(shuffled[row["id"]])[None].to(device)
        extra = {}
        if args.analysis_config:
            map_logits, logits = analysis(source)
            if args.type_only:   # ablation A1: severity bins collapsed (as train.condition_collapse: type_only)
                from basicsr.models.severity_full_finetune_model import collapse_severity
                map_logits, logits = collapse_severity(map_logits, bin_dim=1), collapse_severity(logits, bin_dim=-1)
            logits = logits[None]
            if args.map and args.map_mode != "none":   # none: map path off, global FiLM only
                extra = {"map_logits": map_logits[None]}
        else:
            logits = analysis(source)
        if args.colour_head:   # P1: colour statistics of the FULL image (also when restoring tiles)
            from basicsr.archs.severity_conditioned_p_restormer_arch import image_colour_stats
            extra["image_stats"] = image_colour_stats(image)
        if args.tile:   # restorer on tiles; the condition is still the FULL image's (as in training)
            return tiled(lambda x: net(x, logits.expand(x.shape[0], *logits.shape[1:]),
                                       **{k: v.expand(x.shape[0], *v.shape[1:]) for k, v in extra.items()}),
                         image, args.tile, args.tile_overlap, args.tile_batch, args.tile_blend)
        return net(image, logits, **extra)
    return run, {"restorer_M": count(net), "analysis_M": count(analysis)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["dcpt", "frozen", "full"])
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--backbone", default="nafnet", choices=["nafnet", "restormer"],
                        help="--mode full only; give the matching Stage-2 --generator/--extractor")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--param_key", default="params_ema", help="falls back to params")
    parser.add_argument("--generator", default=str(STAGE2_DIR / "net_g_latest.pth"))
    parser.add_argument("--extractor", default=str(STAGE2_DIR / "net_extractor_latest.pth"))
    parser.add_argument("--test_root", default="/scratch/p26cs0003/krish/datasets/CDD11/test")
    parser.add_argument("--out_dir", default="/scratch/p26cs0003/krish/severity_full/eval")
    parser.add_argument("--limit_per_setting", type=int, default=0, help="debug only")
    parser.add_argument("--shuffle_condition", action="store_true")
    parser.add_argument("--no_calibrator", action="store_true")
    parser.add_argument("--no_gate", action="store_true")
    parser.add_argument("--constant_condition", action="store_true", help="evaluate the constant-condition control")
    parser.add_argument("--no_condition", action="store_true",
                        help="ablation A0: network built with condition_mode none (trained without conditioning)")
    parser.add_argument("--type_only", action="store_true",
                        help="ablation A1 / test-time probe: severity bins collapsed to [absent, present / (K - 1) ...] "
                             "in the image and map logits (needs --analysis_config)")
    parser.add_argument("--temperatures", type=float, nargs="+", default=None, help="one per type")
    parser.add_argument("--num_types", type=int, default=4,
                        help="--mode full: 10 for the Sev10D-data ablation of Plan B (extractor + condition rows)")
    parser.add_argument("--analysis_config", default=None,
                        help="--mode full: Sev10D Stage 2 YAML of a MAP head (e.g. options/sev10d/"
                             "stage2_cdd_restormer_enctap.yml); with --generator/--extractor of that Stage 2 "
                             "(signal ablation S0 / S1)")
    parser.add_argument("--map", action="store_true",
                        help="S1: SeverityConditionedMapRestormer, conditioned on the image logits + the map")
    parser.add_argument("--map_mode", default="full", choices=["full", "flat", "shuffle", "none"],
                        help="--map only, diagnostic: flat = map embedding averaged over cells; shuffle = cells "
                             "permuted (fixed seed); none = map path off (global FiLM only)")
    parser.add_argument("--colour_head", action="store_true",
                        help="arm P1: SeverityConditionedPRestormer with the output colour head")
    parser.add_argument("--scale_matched", action="store_true",
                        help="arm P2: SeverityConditionedPRestormer with scale-matched FiLM placement")
    parser.add_argument("--photometric", action="store_true",
                        help="arm PH: SeverityConditionedPhotometricRestormer (with --map): + per-pixel illumination "
                             "and SNR maps computed from the input (early patch embedding + full-res FiLM)")
    parser.add_argument("--photo_mode", default="full", choices=["full", "flat"],
                        help="--photometric only, diagnostic: flat = each photometric map replaced by its image mean")
    parser.add_argument("--tile", type=int, default=0,
                        help="--mode full: restore in overlapping tile x tile windows (0 = whole image)")
    parser.add_argument("--tile_overlap", type=int, default=32)
    parser.add_argument("--tile_batch", type=int, default=8)
    parser.add_argument("--tile_blend", default="mean", choices=["mean", "hann"],
                        help="how overlapping tiles are merged (hann = cosine-ramped, seam-free)")
    parser.add_argument("--error_bands", action="store_true",
                        help="also split each image's MSE into dc / low / mid / high spatial-frequency bands and "
                             "the part a per-image affine colour fit removes (per_image + summary 'error_bands')")
    parser.add_argument("--regions", action="store_true",
                        help="composite manifests (rows with mask_path, e.g. scripts/sev10d/cdd_composites.py): also "
                             "PSNR on the A side (mask >= 0.95), the B side (mask <= 0.05) and the soft boundary "
                             "between them (per_image psnr_a / psnr_b / psnr_edge; summary 'regions')")
    parser.add_argument("--brightness_bands", action="store_true",
                        help="also PSNR and high-frequency error on the darkest / middle / brightest third of each "
                             "image's pixels, ranked by the degraded input's local illumination (arm PH's L map) "
                             "(per_image psnr_dark / psnr_midtone / psnr_bright, ...; summary 'brightness_bands')")
    parser.add_argument("--passes", type=int, default=1,
                        help="recurrent test: pass p > 1 feeds the clamped output of pass p - 1 back through the full "
                             "network (analysis recomputed from it); pass p is saved as <tag>_pass<p> (pass 1 as <tag>)")
    parser.add_argument("--rhead", default=None,
                        help="arm R-head: trained analyzer head (net_rhead_<iter>.pth); needs --analysis_config and "
                             "the Stage-2 --generator / --extractor the head was trained from")
    parser.add_argument("--manifest", default=None,
                        help="evaluate the rows of this jsonl {id, setting, lq_path, gt_path} instead of the "
                             "CDD-11 test folders (e.g. the same-scene composite test set)")
    parser.add_argument("--protocol", default="cdd11", choices=["cdd11", "aio", "allweather"],
                        help="aio = 3D / 5D benchmark tests (needs --manifest aio/test_*.jsonl): crop to a multiple of "
                             "16, seeded uint8 noise, scikit-image PSNR / SSIM on the unrounded output, as PromptIR / "
                             "AdaIR; our usual uint8 PSNR and Gaussian SSIM are kept per image (psnr_uint8, ssim_gauss). "
                             "allweather = All-Weather tests (needs --manifest allweather/test*.jsonl): whole image, "
                             "Y-channel PSNR / SSIM of the uint8 output as Histoformer's compute_psnr.py "
                             "(allweather_metrics); RGB uint8 PSNR and Gaussian SSIM kept per image (psnr_rgb, ssim_rgb)")
    parser.add_argument("--onerestore_metrics", action="store_true",
                        help="also compute OneRestore's cal_psnr_ssim.py PSNR / SSIM (uint8 output, scikit-image, 7x7 "
                             "uniform window): per_image psnr_or / ssim_or, summary 'onerestore'")
    args = parser.parse_args()
    if args.protocol == "aio" and (not args.manifest or args.shuffle_condition):
        raise ValueError("--protocol aio needs --manifest and no --shuffle_condition")
    if args.protocol == "allweather" and (not args.manifest or args.shuffle_condition):
        raise ValueError("--protocol allweather needs --manifest and no --shuffle_condition")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run, params = build(args, device)
    records = manifest_records(args.manifest) if args.manifest else cdd11_test_records(args.test_root)
    if args.limit_per_setting:
        seen = defaultdict(int)
        records = [r for r in records if (seen.__setitem__(r["setting"], seen[r["setting"]] + 1)
                                          or seen[r["setting"]] <= args.limit_per_setting)]

    if args.passes < 1:
        raise ValueError("--passes must be >= 1")
    if args.passes > 1 and args.shuffle_condition:
        raise ValueError("--passes > 1 is not defined with --shuffle_condition")
    # one (psnr, ssim, per_image) per pass; pass p > 1 restores the clamped output of pass p - 1 with the full
    # network, so the analysis (severity logits + map) is recomputed from that output
    passes = [(defaultdict(list), defaultdict(list), []) for _ in range(args.passes)]
    start = time.time()
    with torch.inference_mode():
        for index, row in enumerate(records):
            if args.protocol == "aio":
                image, gt_t = (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None] for x in aio_pair(row))
                image = image.to(device)
            else:
                image = read_rgb_tensor(row["lq_path"])[None].to(device)
                gt_t = read_rgb_tensor(row["gt_path"])[None]
            gt = gt_t.numpy()
            source = image
            for psnr, ssim, per_image in passes:
                out_t = run(source, row).clamp(0, 1).float()
                source = out_t
                output = out_t.cpu().numpy()
                ours = calculate_psnr(output, gt, 0), calculate_ssim(output, gt, 0)
                used = (aio_metrics(output, gt) if args.protocol == "aio"
                        else allweather_metrics(output, gt) if args.protocol == "allweather" else ours)
                psnr[row["setting"]].append(used[0])
                ssim[row["setting"]].append(used[1])
                # per-image records (same format as scripts/sev10d/evaluate_stage3.py) for paired comparisons
                per_image.append({"id": row["id"], "group": row["setting"],
                                  "psnr": float(psnr[row["setting"]][-1]), "ssim": float(ssim[row["setting"]][-1])})
                if args.protocol == "aio":
                    per_image[-1].update(psnr_uint8=float(ours[0]), ssim_gauss=float(ours[1]))
                elif args.protocol == "allweather":
                    per_image[-1].update(psnr_rgb=float(ours[0]), ssim_rgb=float(ours[1]))
                if args.onerestore_metrics:
                    per_image[-1].update(zip(("psnr_or", "ssim_or"), onerestore_metrics(output, gt)))
                if args.error_bands:
                    # on the uint8-rounded output, as PSNR is measured
                    per_image[-1].update(error_bands(torch.round(out_t * 255) / 255, gt_t.to(device)))
                if args.regions:
                    per_image[-1].update(region_psnr(output, gt, row))
                if args.brightness_bands:
                    # bands from the ORIGINAL degraded input (also for pass > 1); uint8-rounded output, as PSNR
                    per_image[-1].update(brightness_bands(torch.round(out_t * 255) / 255, gt_t.to(device), image))
            if index % 200 == 0:
                print(f"{index}/{len(records)} {row['setting']} psnr=" + " -> ".join(
                    f"{p[0][row['setting']][-1]:.2f}" for p in passes), flush=True)
    seconds_per_image = (time.time() - start) / max(len(records), 1)
    for number, (psnr, ssim, per_image) in enumerate(passes, 1):
        # pass 1 is written under --tag exactly as before; pass p > 1 under <tag>_pass<p>
        report(args, args.tag if number == 1 else f"{args.tag}_pass{number}", number, records, params, psnr, ssim,
               per_image, seconds_per_image)


def report(args, tag, number, records, params, psnr, ssim, per_image, seconds_per_image):
    table = []
    groups = list(CDD11_SETTINGS) + [g for g in dict.fromkeys(r["setting"] for r in records) if g not in CDD11_SETTINGS]
    for setting in groups:
        if psnr[setting]:
            table.append({"setting": setting, "label": TRIPLES.get(setting, setting),
                          "psnr": float(np.mean(psnr[setting])), "ssim": float(np.mean(ssim[setting])),
                          "n": len(psnr[setting])})
    summary = {
        "tag": tag, "passes": args.passes, "pass": number, "mode": args.mode, "ckpt": args.ckpt, "flags": {
            k: getattr(args, k) for k in ("shuffle_condition", "no_calibrator", "no_gate", "constant_condition",
                                          "no_condition", "type_only",
                                          "temperatures", "num_types", "analysis_config", "map", "map_mode", "colour_head", "scale_matched", "photometric", "photo_mode",
                                          "tile", "tile_overlap", "tile_blend", "manifest", "protocol",
                                          "brightness_bands", "rhead")},
        "avg_psnr": float(np.mean([r["psnr"] for r in table])),
        "avg_ssim": float(np.mean([r["ssim"] for r in table])),
        "seconds_per_image": seconds_per_image,   # all passes
        **params, "per_setting": table, "per_image": per_image,
    }
    if args.error_bands:
        # energy-weighted shares per group: sum of band MSE / sum of MSE over the group's images
        bands = {}
        for setting in [r["setting"] for r in table] + ["ALL"]:
            rows = [r for r in per_image if setting in ("ALL", r["group"])]
            total = sum(r["mse"] for r in rows)
            bands[setting] = {**{f"share_{b}": sum(r[f"mse_{b}"] for r in rows) / total for b, _, _ in BANDS},
                              "share_affine_fixable": sum(r["mse"] - r["mse_after_affine"] for r in rows) / total,
                              "psnr_gain_if_affine_fixed": float(np.mean(
                                  [10 * np.log10(r["mse"] / max(r["mse_after_affine"], 1e-12)) for r in rows]))}
        summary["error_bands"] = bands
    if args.onerestore_metrics:
        # per-setting means, then the unweighted mean of the setting means (as the 11-setting average above)
        per = {r["setting"]: {k: float(np.mean([p[k] for p in per_image if p["group"] == r["setting"]]))
                              for k in ("psnr_or", "ssim_or")} for r in table}
        summary["onerestore"] = {**per, "avg": {k: float(np.mean([v[k] for v in per.values()]))
                                                for k in ("psnr_or", "ssim_or")}}
    if args.regions:
        # mean of per-image region PSNRs per group (images whose region has < 1,000 pixels are skipped there)
        summary["regions"] = {
            g: {k: float(np.mean(v)) if v else None for k, v in
                ((k, [r[k] for r in per_image if g in ("ALL", r["group"]) and r.get(k) is not None])
                 for k in ("psnr_a", "psnr_b", "psnr_edge"))}
            for g in [r["setting"] for r in table] + ["ALL"]}
    if args.brightness_bands:
        # per group and band: mean per-image band PSNR, mean band illumination, and the energy-weighted share of
        # the band's error at periods < 8 px
        summary["brightness_bands"] = {
            g: {k: v for name in BRIGHTNESS_BANDS for k, v in (
                (f"psnr_{name}", float(np.mean([r[f"psnr_{name}"] for r in rows]))),
                (f"illum_{name}", float(np.mean([r[f"illum_{name}"] for r in rows]))),
                (f"share_high_{name}", sum(r[f"mse_high_{name}"] for r in rows)
                 / max(sum(r[f"mse_{name}"] for r in rows), 1e-12)))}
            for g in [r["setting"] for r in table] + ["ALL"]
            for rows in [[r for r in per_image if g in ("ALL", r["group"])]]}
    out = Path(remap(args.out_dir))   # SEV10D_REMAP; ckpt/test/image paths are remapped where they are read
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    with open(out / f"{tag}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["setting", "label", "psnr", "ssim", "n"])
        writer.writeheader()
        writer.writerows(table)
    print(f"\n== {tag} ({args.mode}) ==")
    for r in table:
        print(f"{r['label']:>15s}  {r['psnr']:6.2f}  {r['ssim']:.4f}")
    print(f"{'avg' if args.manifest else '11-cat avg':>15s}  {summary['avg_psnr']:6.2f}  {summary['avg_ssim']:.4f}")
    if args.error_bands:
        print(f"\n{'error share':>15s}  {'dc':>6s} {'low':>6s} {'mid':>6s} {'high':>6s}  affine-fixable  dB if fixed")
        for g, b in summary["error_bands"].items():
            print(f"{TRIPLES.get(g, g):>15s}  " + " ".join(f"{100 * b[f'share_{k}']:5.1f}%" for k, _, _ in BANDS)
                  + f"  {100 * b['share_affine_fixable']:13.1f}%  {b['psnr_gain_if_affine_fixed']:+10.2f}")
    if args.onerestore_metrics:
        print(f"\n{'OneRestore':>15s}  {'PSNR':>6s}  {'SSIM':>6s}")
        for g, v in summary["onerestore"].items():
            print(f"{TRIPLES.get(g, g):>15s}  {v['psnr_or']:6.2f}  {v['ssim_or']:.4f}")
    if args.regions:
        print(f"\n{'region PSNR':>22s}  {'A side':>7s} {'B side':>7s} {'edge':>7s}")
        for g, v in summary["regions"].items():
            print(f"{g:>22s}  " + " ".join(f"{v[k]:7.2f}" if v[k] is not None else f"{'-':>7s}"
                                          for k in ("psnr_a", "psnr_b", "psnr_edge")))
    if args.brightness_bands:
        print(f"\n{'brightness band':>15s}  " + "  ".join(f"{n:>21s}" for n in BRIGHTNESS_BANDS))
        print(f"{'':>15s}  " + "  ".join(f"{'L':>5s} {'PSNR':>6s} {'high%':>8s}" for _ in BRIGHTNESS_BANDS))
        for g, v in summary["brightness_bands"].items():
            print(f"{TRIPLES.get(g, g):>15s}  " + "  ".join(
                f"{v[f'illum_{n}']:5.2f} {v[f'psnr_{n}']:6.2f} {100 * v[f'share_high_{n}']:7.1f}%" for n in BRIGHTNESS_BANDS))
    print(f"params: restorer {params['restorer_M']:.1f}M + analysis {params['analysis_M']:.1f}M")
    print(f"saved: {out / (tag + '.json')}")


if __name__ == "__main__":
    main()
