#!/usr/bin/env python3
"""Phase 7b: verify every plan row was rendered, decode-check images, write canonical manifests,
render audit and a dataset card."""
import argparse
import json
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sev10d.pack import PackReader  # noqa: E402

_READER = PackReader()


def check(rec):
    try:
        img = _READER.read_rgb(rec[0], rec[1], rec[2])
        return img.size > 0
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--card", default=None, help="dataset-card text (v2 per-benchmark corpora); default: the v1 card")
    args = parser.parse_args()
    report = {"schema": "sev10d_render_audit_v1", "splits": {}}
    scenes = {}
    for split in ("train", "val"):
        plan = [json.loads(l) for l in (args.root / "plans" / f"{split}.jsonl").open()]
        parts = sorted((args.root / "data/manifests/parts").glob(f"{split}.part_*.jsonl"))
        by_id = {}
        for p in parts:
            for l in p.open():
                r = json.loads(l)
                by_id[r["plan_id"]] = r
        missing = [r["plan_id"] for r in plan if r["plan_id"] not in by_id]
        if missing:
            raise SystemExit(f"{split}: {len(missing)} plan rows not rendered, e.g. {missing[:5]}")
        ordered = [by_id[r["plan_id"]] for r in plan]
        with Pool(args.workers) as pool:
            ok = pool.map(check, [(r["image_pack"], r["image_offset"], r["image_nbytes"]) for r in ordered],
                          chunksize=256)
        bad = [r["plan_id"] for r, good in zip(ordered, ok) if not good]
        if bad:
            raise SystemExit(f"{split}: {len(bad)} unreadable images, e.g. {bad[:5]}")
        out = args.root / "data/manifests" / f"{split}.jsonl"
        if out.exists() and not args.overwrite:
            raise FileExistsError(out)
        tmp = out.with_suffix(".jsonl.partial")
        with tmp.open("w") as handle:
            for r in ordered:
                handle.write(json.dumps(r, sort_keys=True) + "\n")
        os.replace(tmp, out)
        scenes[split] = {r["scene_id"] for r in ordered}
        psnr = np.array([r["input_psnr"] for r in ordered])
        report["splits"][split] = {
            "records": len(ordered), "scenes": len(scenes[split]),
            "k_hist": dict(sorted(Counter(r["k"] for r in ordered).items())),
            "compositions": len(Counter(r["composition"] for r in ordered)),
            "datasets": dict(Counter(r["dataset"] for r in ordered)),
            "input_psnr": {"p10": float(np.percentile(psnr, 10)), "median": float(np.median(psnr)),
                           "p90": float(np.percentile(psnr, 90))}}
    if scenes["train"] & scenes["val"]:
        raise SystemExit("train/val scene overlap")
    report["source_disjoint"] = True
    (args.root / "data/reports").mkdir(parents=True, exist_ok=True)
    (args.root / "data/reports/render_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    card = args.root / "DATASET_CARD.md"
    if args.card:
        card.write_text(args.card.rstrip() + "\n\n" + f"Counts: {json.dumps({s: v['records'] for s, v in report['splits'].items()})}.\n")
        print(json.dumps(report, indent=2))
        return
    card.write_text(
        "# Sev10D synthetic corpus v1\n\n"
        "Stream B of the Sev10D Stage-1/2 training data: clean scenes from standard restoration datasets "
        "(DIV2K, Flickr2K, BSD400, WED, GoPro, DPDD, LOLv1, RESIDE-OTS subset, Rain13K, Snow100K), "
        "screened against all test sets and all CDD-11 images, rendered with 10 degradations "
        "(low, haze, rain, snow, noise, motion, defocus, jpeg, mosaic, inpaint), single or mixed (k<=5).\n\n"
        f"Counts: {json.dumps({s: v['records'] for s, v in report['splits'].items()})}.\n\n"
        "Provenance: sources/ (inventory, screening, routing, sources_v1), assets/asset_provenance.json, "
        "calibration/, plans/summary.json, data/reports/render_audit.json. Original datasets keep their licences "
        "(research use).\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
