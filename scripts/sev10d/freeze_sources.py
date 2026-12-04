#!/usr/bin/env python3
"""Phase 2.6-2.7: freeze the Stream B source pool with tiers, eligibility, label masks and split.

Eligibility (types a scene may receive); "outdoor" = CLIP outdoor-vs-indoor decision (sev10d_outdoor_v1):
  HQ, outdoor              : all 10
  HQ, indoor               : no haze/rain/snow
  web (outdoor only)       : low, haze, rain, snow, noise, motion, defocus, jpeg (never mosaic/inpaint).
                             Applied JPEG is q <= 50, which dominates the sources' own high-quality JPEG,
                             so an applied-JPEG label stays valid; "JPEG absent" stays unknown.
  dataset exceptions       : lolv1 -> no low ; gopro -> no motion
Labels that are UNKNOWN when the type is not applied ("absent_unknown"):
  web -> jpeg, noise (source may already carry compression/noise) ; lolv1 -> noise
`reject`-routed images are dropped; web sources must be outdoor-routed; Snow100K is capped (seeded).
"""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sev10d.types import TYPES, WEATHER  # noqa: E402

ALL = set(TYPES)


def eligibility(row):
    outdoor = bool(row["outdoor"])
    if row["tier"] == "HQ":
        allowed = set(ALL) if outdoor else ALL - WEATHER
        absent_unknown = set()
    else:
        allowed = {"low", "haze", "rain", "snow", "noise", "motion", "defocus", "jpeg"}
        absent_unknown = {"jpeg", "noise"}
    if row["dataset"] == "lolv1":
        allowed.discard("low")
        absent_unknown.add("noise")
    if row["dataset"] == "gopro":
        allowed.discard("motion")
    return sorted(allowed, key=TYPES.index), sorted(absent_unknown, key=TYPES.index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1"))
    parser.add_argument("--snow100k-cap", type=int, default=5450)   # ~5,000 train + ~450 val
    parser.add_argument("--val-fraction", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    src = args.root / "sources"
    out_path = src / "sources_v1.jsonl"
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists; sources are frozen provenance")
    rows = [json.loads(l) for l in (src / "pool_routed.jsonl").open()]
    kept, dropped = [], Counter()
    for r in rows:
        if r["route"] == "reject":
            dropped[(r["dataset"], "reject")] += 1
        elif r["tier"] == "web" and not r["outdoor"]:
            dropped[(r["dataset"], "web_not_outdoor")] += 1
        else:
            kept.append(r)
    snow = sorted([r for r in kept if r["dataset"] == "snow100k"], key=lambda r: r["path"])
    random.Random(f"{args.seed}|snow").shuffle(snow)
    over = {r["path"] for r in snow[args.snow100k_cap:]}
    dropped[("snow100k", "cap")] += len(over)
    kept = [r for r in kept if r["path"] not in over]

    records = []
    for r in kept:
        allowed, absent_unknown = eligibility(r)
        scene_id = hashlib.sha256(r["id"].encode()).hexdigest()[:16]
        h = int(hashlib.sha256(f"{args.seed}|split|{r['id']}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        records.append({"scene_id": scene_id, "id": r["id"], "dataset": r["dataset"], "tier": r["tier"],
                        "route": r["route"], "outdoor": bool(r["outdoor"]), "path": r["path"], "width": r["width"], "height": r["height"],
                        "allowed": allowed, "absent_unknown": absent_unknown,
                        "split": "val" if h < args.val_fraction else "train"})
    records.sort(key=lambda r: (r["split"], r["dataset"], r["id"]))
    if len({r["scene_id"] for r in records}) != len(records):
        raise AssertionError("scene_id collision")
    with out_path.open("w") as handle:
        for r in records:
            handle.write(json.dumps(r, sort_keys=True) + "\n")
    table = defaultdict(lambda: defaultdict(int))
    for r in records:
        group = f"{r['tier']}_{'outdoor' if 'haze' in r['allowed'] else 'indoor'}"
        table[r["split"]][group] += 1
        table[r["split"]][f"ds:{r['dataset']}"] += 1
    summary = {"schema": "sev10d_sources_v1", "seed": args.seed, "records": len(records),
               "per_split": {k: dict(v) for k, v in table.items()},
               "dropped": {f"{d}:{why}": n for (d, why), n in sorted(dropped.items())},
               "sha256_ids_in_order": hashlib.sha256("\n".join(r["id"] for r in records).encode()).hexdigest()}
    (src / "sources_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
