#!/usr/bin/env python3
"""Phase 7: render one shard of the frozen Stream B plan (CPU) into one append-only pack.

Deterministic: each image depends only on its plan row (render_seed), the frozen assets and the
frozen bins. Resumable at shard granularity: a shard whose pack and manifest part both exist is skipped.
Records carry image_pack / image_offset / image_nbytes (see sev10d/pack.py).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sev10d import ops  # noqa: E402
from sev10d.assets import SnowMaskBank, scene_assets  # noqa: E402
from sev10d.pack import PackWriter  # noqa: E402
from sev10d.types import TYPES  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1"))
    parser.add_argument("--bins", type=Path, required=True, help="frozen calibrated severity-bin YAML")
    parser.add_argument("--split", action="append", default=None)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--limit", type=int, default=0, help="pilot: render only the first N rows of the shard")
    parser.add_argument("--out-subdir", default="data", help="pilot runs use a separate subdir")
    parser.add_argument("--assets", type=Path, default=None, help="assets dir (default <root>/assets; v2 corpora reuse v1's)")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.bins.open())
    assets = {}
    adir = args.assets or args.root / "assets"
    for line in (adir / "source_assets.jsonl").open():
        rec = json.loads(line)
        assets[rec["scene_id"]] = rec
    bank = SnowMaskBank(adir)
    data = args.root / args.out_subdir
    for split in args.split or ["train", "val"]:
        rows = [json.loads(l) for l in (args.root / "plans" / f"{split}.jsonl").open()]
        rows = [r for n, r in enumerate(rows) if n % args.num_shards == args.shard_index]
        rows.sort(key=lambda r: (r["scene_id"], r["plan_id"]))       # reuse loaded scene assets
        if args.limit:
            rows = rows[:args.limit]
        pack_path = data / "packs" / f"{split}_{args.shard_index:03d}.pack"
        part = data / "manifests/parts" / f"{split}.part_{args.shard_index:03d}.jsonl"
        if pack_path.is_file() and part.is_file():
            print(json.dumps({"split": split, "shard": args.shard_index, "status": "complete, skipped"}), flush=True)
            continue
        part.parent.mkdir(parents=True, exist_ok=True)
        writer = PackWriter(pack_path)
        records, cached_id, clean, sa = [], None, None, None
        start = time.time()
        for n, row in enumerate(rows, 1):
            if row["scene_id"] != cached_id:
                clean, sa = scene_assets(assets[row["scene_id"]], bank)
                cached_id = row["scene_id"]
            bins = {t: b for t, b in zip(TYPES, row["severity_bins"]) if b > 0}
            image, params = ops.render(clean, row["active_degradations"], bins, np.random.default_rng(row["render_seed"]),
                                       cfg, sa)
            u8 = ops.to_uint8(image)
            offset, nbytes = writer.add_png(u8)
            rec = dict(row)
            rec.update({"schema": "sev10d_synthetic_v1", "image_pack": str(pack_path.resolve()),
                        "image_offset": offset, "image_nbytes": nbytes,
                        "source_image": assets[row["scene_id"]]["clean"], "rendering_parameters": params,
                        "input_psnr": round(ops.psnr(clean, u8.astype(np.float32) / 255.0), 4),
                        "bins_version": cfg.get("version"),
                        "label_note": "Severity is the logged rendering-parameter bin, not a perceptual label."})
            records.append(rec)
            if n % 500 == 0 or n == len(rows):
                print(json.dumps({"split": split, "shard": args.shard_index, "done": n, "of": len(rows),
                                  "img_per_s": round(n / (time.time() - start), 2)}), flush=True)
        writer.close()
        tmp = part.with_name(part.name + ".partial")
        with tmp.open("w") as handle:
            for rec in records:
                handle.write(json.dumps(rec, sort_keys=True) + "\n")
        os.replace(tmp, part)


if __name__ == "__main__":
    main()
