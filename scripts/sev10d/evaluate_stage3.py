#!/usr/bin/env python3
"""Evaluate a Sev10D Stage 3 checkpoint on the cached official CDD-11 test set (2,200 images).

Full image, padded inside the network to a multiple of 16, RGB, crop_border 0, uint8-rounded
PSNR / SSIM (same metric code as scripts/evaluate_cdd11_full.py), EMA weights by default.
Writes <out>.json with per-setting means and per-image records (id, setting, psnr, ssim), the format
used by the paired comparisons (ablations/scripts/compare.py-style Wilcoxon / bootstrap).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from basicsr.archs import build_network  # noqa: E402
from basicsr.data.sev10d_dataset import Sev10DConditionedDataset  # noqa: E402
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim  # noqa: E402
from basicsr.utils.severity_full_analysis import load_state  # noqa: E402
from sev10d.pack import remap, remap_text  # noqa: E402

SINGLE, DOUBLE = {"low", "haze", "rain", "snow"}, {"low_haze", "low_rain", "low_snow", "haze_rain", "haze_snow"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="the Stage 3 training YAML (network_g)")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--param-key", default="params_ema")
    parser.add_argument("--manifest", default=None, help="default: test_full.jsonl next to the config's train manifest")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    opt = yaml.safe_load(remap_text(open(args.config).read()))
    if args.manifest is None:
        args.manifest = str(Path(opt["datasets"]["train"]["manifest"]).with_name("test_full.jsonl"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_network(opt["network_g"])
    net.load_state_dict(load_state(remap(args.ckpt), args.param_key), strict=True)
    if opt.get("train", {}).get("fused_layernorm", False):           # speed only, same math
        from basicsr.archs.restormer_arch import enable_fused_layernorm
        enable_fused_layernorm(net)
    net.to(device).eval()
    data = Sev10DConditionedDataset({"manifest": remap(args.manifest), "phase": "val"})
    per_image, psnr, ssim = [], defaultdict(list), defaultdict(list)
    with torch.inference_mode():
        for i in range(len(data)):
            d = data[i]
            out = net(d["lq"][None].to(device), d["cond_map"][None].to(device), d["cond_global"][None].to(device))
            out = out.clamp(0, 1).float().cpu().numpy()
            gt = d["gt"][None].numpy()
            p, s = calculate_psnr(out, gt, 0), calculate_ssim(out, gt, 0)
            psnr[d["setting"]].append(p)
            ssim[d["setting"]].append(s)
            per_image.append({"id": data.records[i]["id"], "group": d["setting"], "psnr": float(p), "ssim": float(s)})
            if i % 200 == 0:
                print(f"{i}/{len(data)} {d['setting']} psnr={p:.2f}", flush=True)
    table = {k: {"psnr": float(np.mean(psnr[k])), "ssim": float(np.mean(ssim[k])), "n": len(psnr[k])} for k in sorted(psnr)}
    group = lambda names: float(np.mean([table[k]["psnr"] for k in table if k in names]))  # noqa: E731
    summary = {"config": args.config, "ckpt": args.ckpt, "param_key": args.param_key,
               "avg_psnr": float(np.mean([v["psnr"] for v in table.values()])),
               "avg_ssim": float(np.mean([v["ssim"] for v in table.values()])),
               "single_psnr": group(SINGLE), "double_psnr": group(DOUBLE),
               "triple_psnr": group(set(table) - SINGLE - DOUBLE), "per_setting": table, "per_image": per_image}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_image"}, indent=2))


if __name__ == "__main__":
    main()
