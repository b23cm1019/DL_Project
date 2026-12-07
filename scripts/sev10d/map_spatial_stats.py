#!/usr/bin/env python3
"""How much SPATIAL information do the EncTap severity maps carry on the CDD-11 test images?

Runs the frozen EncTap Stage 2 analysis copy (the same model, checkpoint and padding as the S0/S1 cache,
scripts/sev10d/cache_conditions.py) on every test image and measures, per image, on the calibrated per-cell
probabilities p_cell [10 types x 4 bins] (the 40 numbers each cell feeds the projector; calibrator = identity):

  energy_share         spatial variance of p_cell (summed over the 40 dims) / mean ||p_cell||^2
                       -> how much of the per-cell condition is NOT the image-wide constant
  within_<c>crop       mean variance inside c x c pixel windows (all positions, stride 1 cell) / total variance
                       -> how much of that spatial variation one training crop of size c can see
  dev_cells            mean ||p_cell - mean_cells(p)||        (cell-to-cell spread)
  dev_mean_vs_image    ||mean_cells(p) - p_image||             (map average vs the image-level head)
  per type (low, haze, rain, snow): image presence, map presence mean, share of cells present (p > 0.5),
                       mean / std over present cells of the expected severity bin E[bin | present]

Writes <out>.json (per image + per-setting means + overall) and prints the per-setting table.
Works on any server: every path goes through SEV10D_REMAP.

  python scripts/sev10d/map_spatial_stats.py                        # all 2,200 test images (~20-40 min on a GPU)
  python scripts/sev10d/map_spatial_stats.py --limit_per_setting 2  # quick check
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_conditions import AnalysisCopy  # noqa: E402
from basicsr.utils.severity_full_analysis import CDD11_SETTINGS, cdd11_test_records, read_rgb_tensor  # noqa: E402
from sev10d.pack import remap  # noqa: E402
from sev10d.types import TYPES  # noqa: E402

ENCTAP = "/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models"
CDD_TYPES = ("low", "haze", "rain", "snow")


def window_variance(x, cells):
    """x [D, h, w] -> mean over all cells x cells windows (stride 1) of the variance summed over D."""
    if x.shape[-2] < cells or x.shape[-1] < cells:
        return float("nan")
    m1 = F.avg_pool2d(x[None], cells, stride=1)
    m2 = F.avg_pool2d((x * x)[None], cells, stride=1)
    return float((m2 - m1 * m1).clamp_min(0).sum(1).mean())


def image_stats(map_logits, image_logits, setting, crops):
    p = map_logits.float().softmax(1)                     # [T, K, h, w]
    pi = image_logits.float().softmax(-1)                 # [T, K]
    t, k, h, w = p.shape
    flat = p.reshape(t * k, h, w)
    mean_cell = flat.mean((1, 2), keepdim=True)
    total = float(((flat - mean_cell) ** 2).sum(0).mean())
    energy = float((flat ** 2).sum(0).mean())
    row = {"setting": setting, "cells": [h, w], "energy_share": total / energy,
           "dev_cells": float((flat - mean_cell).norm(dim=0).mean()),
           "dev_mean_vs_image": float((mean_cell[:, 0, 0] - pi.reshape(-1)).norm())}
    for c in crops:
        row[f"within_{c}crop"] = window_variance(flat, c // 8) / max(total, 1e-12)
    active = set(setting.split("_"))
    types = {}
    for name in CDD_TYPES:
        i = TYPES.index(name)
        pres = 1 - p[i, 0]
        present = pres > 0.5
        ebin = (p[i, 1:] * torch.arange(1, k, device=p.device, dtype=p.dtype)[:, None, None]).sum(0) / (1 - p[i, 0]).clamp_min(1e-6)
        types[name] = {"in_setting": name in active, "image_presence": float(1 - pi[i, 0]),
                       "map_presence_mean": float(pres.mean()), "cells_present": float(present.float().mean()),
                       "bin_mean": float(ebin[present].mean()) if present.any() else None,
                       "bin_std": float(ebin[present].std(unbiased=False)) if present.any() else None}
    row["types"] = types
    return row


def mean(values):
    values = [v for v in values if v is not None and v == v]
    return sum(values) / len(values) if values else None


def summarise(rows, crops):
    keys = ["energy_share", "dev_cells", "dev_mean_vs_image"] + [f"within_{c}crop" for c in crops]
    out = {}
    for setting in list(CDD11_SETTINGS) + ["ALL"]:
        sel = [r for r in rows if setting in ("ALL", r["setting"])]
        if not sel:
            continue
        s = {"n": len(sel), **{key: mean([r[key] for r in sel]) for key in keys}, "types": {}}
        for name in CDD_TYPES:
            tr = [r["types"][name] for r in sel]
            s["types"][name] = {f: mean([x[f] for x in tr]) for f in
                                ("image_presence", "map_presence_mean", "cells_present", "bin_mean", "bin_std")}
        out[setting] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="options/sev10d/stage2_cdd_restormer_enctap.yml")
    ap.add_argument("--generator", default=f"{ENCTAP}/net_g_latest.pth")
    ap.add_argument("--extractor", default=f"{ENCTAP}/net_extractor_latest.pth")
    ap.add_argument("--test_root", default="/scratch/p26cs0003/krish/datasets/CDD11/test")
    ap.add_argument("--out", default="/scratch/p26cs0003/krish/analysis/map_spatial_stats/enctap_stage2_test",
                    help="output path without extension (SEV10D_REMAP applied)")
    ap.add_argument("--crops", type=int, nargs="+", default=[128, 256], help="training crop sizes to test (px)")
    ap.add_argument("--limit_per_setting", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnalysisCopy(str(ROOT / args.config), args.generator, args.extractor).to(device)
    records = cdd11_test_records(args.test_root)
    if args.limit_per_setting:
        seen = defaultdict(int)
        records = [r for r in records if (seen.__setitem__(r["setting"], seen[r["setting"]] + 1)
                                          or seen[r["setting"]] <= args.limit_per_setting)]
    rows, start = [], time.time()
    with torch.inference_mode():
        for n, r in enumerate(records):
            maps, logits = model(read_rgb_tensor(r["lq_path"])[None].to(device))
            rows.append({"id": r["id"], **image_stats(maps, logits, r["setting"], args.crops)})
            if n % 200 == 0:
                print(json.dumps({"done": n, "of": len(records), "s_per_img": round((time.time() - start) / max(n, 1), 3)}),
                      flush=True)
    summary = summarise(rows, args.crops)
    out = Path(remap(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"config": args.config, "generator": args.generator, "extractor": args.extractor, "n_images": len(rows),
              "minutes": round((time.time() - start) / 60, 1), "per_setting": summary, "per_image": rows}
    out.with_suffix(".json").write_text(json.dumps(report, indent=1))

    wc = [f"within_{c}crop" for c in args.crops]
    print(f"\n{'setting':15s} {'energy%':>8s} " + " ".join(f"{c:>12s}" for c in wc) +
          f" {'dev_cells':>9s} {'mean-img':>9s}   bin std over present cells (low haze rain snow)")
    for setting, s in summary.items():
        bins = " ".join("  -  " if s["types"][t]["bin_std"] is None or not any(
            r["types"][t]["in_setting"] for r in rows if setting in ("ALL", r["setting"]))
            else f"{s['types'][t]['bin_std']:.2f}" for t in CDD_TYPES)
        print(f"{setting:15s} {100 * s['energy_share']:7.2f}% " + " ".join(f"{100 * s[c]:11.1f}%" for c in wc) +
              f" {s['dev_cells']:9.3f} {s['dev_mean_vs_image']:9.3f}   {bins}")
    print(f"\nsaved {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
