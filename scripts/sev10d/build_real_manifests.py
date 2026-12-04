#!/usr/bin/env python3
"""Phase 8: Stream A manifest = DCPT's 10D pre-training data as-is (type-only labels).

Real pairs : GoPro (motion), DPDD inputC (defocus), RESIDE-OTS 2,061x35 (haze), Rain13K (rain),
             Snow100K train (snow), LOLv1 our485 (low)
DCPT online: noise sigma U[1,50], JPEG q in {10..50}, mosaic, inpainting (5-10 lines, 5-10 px) on DFWB
Images whose clean GT matched any test GT / CDD-11 image in screening are excluded (same rule as Stream B).
GoPro subsampling / near-duplicate drops do NOT apply here (parity with DCPT's data).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sev10d.types import TYPES  # noqa: E402

STD = Path("/scratch/p26cs0003/krish/datasets/standard")
ONLINE = {
    "noise": {"sigma": [1, 50]},
    "jpeg": {"quality_choice": [10, 20, 30, 40, 50]},
    "mosaic": {},
    "inpaint": {"lines": [5, 10], "thickness": [5, 10]},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1"))
    args = parser.parse_args()
    flagged = {json.loads(l)["pool"] for l in (args.root / "sources/leakage_pairs.jsonl").open()}
    rows, excluded = [], Counter()

    def add(kind, dataset, lq, gt):
        if str(gt) in flagged:
            excluded[dataset] += 1
            return
        if lq is not None and not Path(lq).is_file() or not Path(gt).is_file():
            excluded[f"{dataset}:missing"] += 1
            return
        rows.append({"stream": "A", "type": kind, "dataset": dataset, "lq_path": None if lq is None else str(lq),
                     "gt_path": str(gt), "online_op": ONLINE.get(kind) if lq is None else None,
                     "active_degradations": [kind]})

    for p in sorted((STD / "GoPro/train/input").glob("*.png")):
        add("motion", "gopro", p, STD / "GoPro/train/target" / p.name)
    for p in sorted((STD / "DPDD/train/inputC").glob("*.png")):
        add("defocus", "dpdd", p, STD / "DPDD/train/target" / p.name)
    for p in sorted((STD / "OTS/hazy").glob("*.jpg")):
        add("haze", "ots", p, STD / "OTS/clear" / (p.name.split("_")[0] + ".jpg"))
    for p in sorted((STD / "Rain13K/train/input").glob("*")):
        add("rain", "rain13k", p, STD / "Rain13K/train/target" / p.name)
    for p in sorted((STD / "Snow100K/train_syn/synthetic").glob("*")):
        add("snow", "snow100k", p, STD / "Snow100K/train/gt" / p.name)
    for p in sorted((STD / "LOLv1/our485/low").glob("*.png")):
        add("low", "lolv1", p, STD / "LOLv1/our485/high" / p.name)
    dfwb = sorted((STD / "DFWB/BSD400").glob("*")) + [p for p in sorted((STD / "DFWB/DIV2K").glob("*.png"))
                                                       if int(p.stem) <= 800] \
        + sorted((STD / "DFWB/Flickr2K").glob("*.png")) + sorted((STD / "DFWB/WED").glob("*"))
    dfwb = [p for p in dfwb if not p.name.startswith("_")]
    for kind in ("noise", "jpeg", "mosaic", "inpaint"):
        for p in dfwb:
            add(kind, f"dfwb_{kind}", None, p)
    out = args.root / "real"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "streamA_train.jsonl").open("w") as handle:
        for r in rows:
            handle.write(json.dumps(r, sort_keys=True) + "\n")
    summary = {"rows": len(rows), "per_type": {t: sum(r["type"] == t for r in rows) for t in TYPES},
               "per_dataset": dict(Counter(r["dataset"] for r in rows)), "excluded": dict(excluded),
               "sampling": "uniform over the 10 types (Sev10DStreamSampler)"}
    (out / "streamA_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
