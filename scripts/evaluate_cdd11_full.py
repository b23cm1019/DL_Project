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


def tiled(fn, image, tile, overlap, batch=8):
    """Run fn on overlapping tile x tile windows (last window flush with the border) and average overlaps.
    Crop-size diagnostic: the restorer then sees inputs closer to its 128-px training crops."""
    _, _, h, w = image.shape
    th, tw = min(tile, h), min(tile, w)
    stride = max(1, tile - overlap)
    ys = sorted(set(list(range(0, h - th, stride)) + [h - th]))
    xs = sorted(set(list(range(0, w - tw, stride)) + [w - tw]))
    coords = [(y, x) for y in ys for x in xs]
    out, cnt = torch.zeros_like(image), torch.zeros_like(image[:, :1])
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        res = fn(torch.cat([image[..., y:y + th, x:x + tw] for y, x in chunk]))
        for k, (y, x) in enumerate(chunk):
            out[..., y:y + th, x:x + tw] += res[k:k + 1]
            cnt[..., y:y + th, x:x + tw] += 1
    return out / cnt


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
        condition_mode="constant" if args.constant_condition else "full",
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
    if args.map:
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
        if p_arm:   # a wrong P flag would silently drop the colour head: refuse
            raise ValueError(f"checkpoint does not match the P flags: missing={missing} unexpected={unexpected}")
        print(f"[WARN] missing={missing} unexpected={unexpected}")
    if args.analysis_config:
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
                         image, args.tile, args.tile_overlap, args.tile_batch)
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
    parser.add_argument("--tile", type=int, default=0,
                        help="--mode full: restore in overlapping tile x tile windows (0 = whole image)")
    parser.add_argument("--tile_overlap", type=int, default=32)
    parser.add_argument("--tile_batch", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run, params = build(args, device)
    records = cdd11_test_records(args.test_root)
    if args.limit_per_setting:
        seen = defaultdict(int)
        records = [r for r in records if (seen.__setitem__(r["setting"], seen[r["setting"]] + 1)
                                          or seen[r["setting"]] <= args.limit_per_setting)]

    psnr, ssim, per_image = defaultdict(list), defaultdict(list), []
    start = time.time()
    with torch.inference_mode():
        for index, row in enumerate(records):
            image = read_rgb_tensor(row["lq_path"])[None].to(device)
            gt = read_rgb_tensor(row["gt_path"])[None].numpy()
            output = run(image, row).clamp(0, 1).float().cpu().numpy()
            psnr[row["setting"]].append(calculate_psnr(output, gt, 0))
            ssim[row["setting"]].append(calculate_ssim(output, gt, 0))
            # per-image records (same format as scripts/sev10d/evaluate_stage3.py) for paired comparisons
            per_image.append({"id": row["id"], "group": row["setting"],
                              "psnr": float(psnr[row["setting"]][-1]), "ssim": float(ssim[row["setting"]][-1])})
            if index % 200 == 0:
                print(f"{index}/{len(records)} {row['setting']} psnr={psnr[row['setting']][-1]:.2f}", flush=True)

    table = []
    for setting in CDD11_SETTINGS:
        if psnr[setting]:
            table.append({"setting": setting, "label": TRIPLES.get(setting, setting),
                          "psnr": float(np.mean(psnr[setting])), "ssim": float(np.mean(ssim[setting])),
                          "n": len(psnr[setting])})
    summary = {
        "tag": args.tag, "mode": args.mode, "ckpt": args.ckpt, "flags": {
            k: getattr(args, k) for k in ("shuffle_condition", "no_calibrator", "no_gate", "constant_condition",
                                          "temperatures", "num_types", "analysis_config", "map", "map_mode", "colour_head", "scale_matched",
                                          "tile", "tile_overlap")},
        "avg_psnr": float(np.mean([r["psnr"] for r in table])),
        "avg_ssim": float(np.mean([r["ssim"] for r in table])),
        "seconds_per_image": (time.time() - start) / max(len(records), 1),
        **params, "per_setting": table, "per_image": per_image,
    }
    out = Path(remap(args.out_dir))   # SEV10D_REMAP; ckpt/test/image paths are remapped where they are read
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}.json").write_text(json.dumps(summary, indent=2))
    with open(out / f"{args.tag}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["setting", "label", "psnr", "ssim", "n"])
        writer.writeheader()
        writer.writerows(table)
    print(f"\n== {args.tag} ({args.mode}) ==")
    for r in table:
        print(f"{r['label']:>15s}  {r['psnr']:6.2f}  {r['ssim']:.4f}")
    print(f"{'11-cat avg':>15s}  {summary['avg_psnr']:6.2f}  {summary['avg_ssim']:.4f}")
    print(f"params: restorer {params['restorer_M']:.1f}M + analysis {params['analysis_M']:.1f}M")
    print(f"saved: {out / (args.tag + '.json')}")


if __name__ == "__main__":
    main()
