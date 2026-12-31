#!/usr/bin/env python3
"""Dense supervision for Stream B: per-type visible-strength maps on the 8x8-pixel cell grid.

Re-renders every finalized Stream B record from its frozen seed with ops.render(return_maps=True),
checks that the re-rendered image is PIXEL-IDENTICAL to the stored one (so every map is aligned with
the image used in training), and stores only the maps:
  <root>/data/maps/packs/<split>_<shard>.pack        zlib(uint8 [5, ceil(H/8), ceil(W/8)]) blobs
  <root>/data/maps/parts/<split>.part_<shard>.jsonl  {plan_id, map_pack, map_offset, map_nbytes, map_shape}
--finalize merges the parts into <root>/data/maps/<split>.jsonl and writes maps_audit.json.
Channel order = sev10d.ops.spatial_types(bins): v1 (low, haze, rain, snow, inpaint), v2 corpora (bins with motion
model 'camera') add motion; map_edges.json records the order as `channels`. Value = round(255 * strength).
The frozen image manifests are never modified.
"""
import argparse
import json
import os
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sev10d import ops  # noqa: E402
from sev10d.assets import SnowMaskBank, scene_assets  # noqa: E402
from sev10d.pack import PackReader, PackWriter  # noqa: E402
from sev10d.types import TYPES  # noqa: E402


def render_shard(args, cfg, split):
    root = args.root
    out = root / args.out_subdir
    pack_path = out / "packs" / f"{split}_{args.shard_index:03d}.pack"
    part = out / "parts" / f"{split}.part_{args.shard_index:03d}.jsonl"
    if pack_path.is_file() and part.is_file():
        print(json.dumps({"split": split, "shard": args.shard_index, "status": "complete, skipped"}), flush=True)
        return
    assets = {}
    adir = args.assets or root / "assets"
    for line in (adir / "source_assets.jsonl").open():
        rec = json.loads(line)
        assets[rec["scene_id"]] = rec
    bank = SnowMaskBank(adir)
    channels = ops.spatial_types(cfg)
    rows = [json.loads(l) for l in (root / "data/manifests" / f"{split}.jsonl").open()]
    rows = [r for n, r in enumerate(rows) if n % args.num_shards == args.shard_index]
    rows.sort(key=lambda r: (r["scene_id"], r["plan_id"]))
    if args.limit:
        rows = rows[:args.limit]
    part.parent.mkdir(parents=True, exist_ok=True)
    writer, reader = PackWriter(pack_path), PackReader()
    records, cached_id, clean, sa = [], None, None, None
    start = time.time()
    for n, row in enumerate(rows, 1):
        if row["scene_id"] != cached_id:
            clean, sa = scene_assets(assets[row["scene_id"]], bank)
            cached_id = row["scene_id"]
        bins = {t: b for t, b in zip(TYPES, row["severity_bins"]) if b > 0}
        image, _, maps = ops.render(clean, row["active_degradations"], bins,
                                    np.random.default_rng(row["render_seed"]), cfg, sa, return_maps=True)
        stored = np.round(reader.read([row["image_pack"], row["image_offset"], row["image_nbytes"]]) * 255.0)
        if not np.array_equal(ops.to_uint8(image), stored.astype(np.uint8)):
            raise AssertionError(f"re-render differs from stored image: {row['plan_id']}")
        cells = ops.cell_maps(maps, image.shape, channels)
        offset, nbytes = writer.add_bytes(zlib.compress(cells.tobytes(), 6))
        records.append({"plan_id": row["plan_id"], "map_pack": str(pack_path.resolve()), "map_offset": offset,
                        "map_nbytes": nbytes, "map_shape": list(cells.shape)})
        if n % 500 == 0 or n == len(rows):
            print(json.dumps({"split": split, "shard": args.shard_index, "done": n, "of": len(rows),
                              "img_per_s": round(n / (time.time() - start), 2)}), flush=True)
    writer.close()
    tmp = part.with_name(part.name + ".partial")
    with tmp.open("w") as handle:
        for rec in records:
            handle.write(json.dumps(rec, sort_keys=True) + "\n")
    os.replace(tmp, part)


def finalize(args, channels):
    out = args.root / args.out_subdir
    audit = {"schema": "sev10d_maps_v1", "channels": list(channels), "cell": ops.MAP_CELL,
             "pixel_identical_rerender": True, "splits": {}}
    reader = PackReader()
    for split in ("train", "val"):
        plan_ids = [json.loads(l)["plan_id"] for l in (args.root / "data/manifests" / f"{split}.jsonl").open()]
        recs = {}
        for part in sorted((out / "parts").glob(f"{split}.part_*.jsonl")):
            for line in part.open():
                r = json.loads(line)
                recs[r["plan_id"]] = r
        missing = [p for p in plan_ids if p not in recs]
        if missing:
            raise AssertionError(f"{split}: {len(missing)} records without maps, e.g. {missing[:3]}")
        with (out / f"{split}.jsonl").open("w") as handle:
            for p in plan_ids:
                handle.write(json.dumps(recs[p], sort_keys=True) + "\n")
        # coverage audit on a deterministic sample: fraction of cells with visible strength >= 0.06
        cover = defaultdict(list)
        for p in plan_ids[::max(1, len(plan_ids) // 2000)]:
            r = recs[p]
            arr = np.frombuffer(zlib.decompress(reader.read_bytes(r["map_pack"], r["map_offset"], r["map_nbytes"])),
                                np.uint8).reshape(r["map_shape"])
            for i, t in enumerate(channels):
                if arr[i].any():
                    cover[t].append(float((arr[i] >= 0.06 * 255).mean()))
        audit["splits"][split] = {"records": len(plan_ids),
                                  "mean_cell_coverage_when_active": {t: round(float(np.mean(v)), 4)
                                                                     for t, v in cover.items()}}
    audit["local_bins"] = local_bin_edges(args, reader, channels)
    (out / "map_edges.json").write_text(json.dumps(audit["local_bins"], indent=2) + "\n")
    (out / "maps_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


def local_bin_edges(args, reader, channels, presence=0.06, sample=4000):
    """Local severity scale from TRAIN maps: for each spatial type, the median visible strength of
    present cells in images of global bin 1 / 2 / 3; local edges are the midpoints. A present cell's
    local bin is 1 / 2 / 3 below / between / above the edges. Types whose medians are not strictly
    increasing (or inpaint, whose mask is binary) use the image's global bin everywhere it is present."""
    out = args.root / args.out_subdir
    man = [json.loads(l) for l in (args.root / "data/manifests/train.jsonl").open()]
    maps = {json.loads(l)["plan_id"]: json.loads(l) for l in (out / "train.jsonl").open()}
    vals = defaultdict(lambda: defaultdict(list))
    for m in man[::max(1, len(man) // sample)]:
        r = maps[m["plan_id"]]
        arr = np.frombuffer(zlib.decompress(reader.read_bytes(r["map_pack"], r["map_offset"], r["map_nbytes"])),
                            np.uint8).reshape(r["map_shape"]).astype(np.float32) / 255.0
        for i, t in enumerate(channels):
            b = m["severity_bins"][TYPES.index(t)]
            if b > 0:
                cells = arr[i][arr[i] >= presence]
                if cells.size:
                    vals[t][b].append(float(np.median(cells)))
    edges = {"presence_lo": 0.02, "presence_hi": presence, "types": {}}
    if tuple(channels) != ops.SPATIAL_TYPES:                 # v1 edges files stay byte-identical
        edges["channels"] = list(channels)
    for t in channels:
        med = [float(np.median(vals[t][b])) if vals[t][b] else None for b in (1, 2, 3)]
        ok = t != "inpaint" and None not in med and med[0] < med[1] < med[2]
        edges["types"][t] = {"median_strength_by_global_bin": med, "mode": "local" if ok else "global",
                             "edges": [round((med[0] + med[1]) / 2, 4), round((med[1] + med[2]) / 2, 4)] if ok else None}
    return edges


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1"))
    parser.add_argument("--bins", type=Path, default=None, help="frozen calibrated bins (default: calibration/)")
    parser.add_argument("--split", action="append", default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="pilot: first N rows of the shard")
    parser.add_argument("--out-subdir", default="data/maps")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--assets", type=Path, default=None, help="assets dir (default <root>/assets; v2 corpora reuse v1's)")
    args = parser.parse_args()
    bins = args.bins or args.root / "calibration/severity_bins_v1_calibrated.yml"
    cfg = yaml.safe_load(bins.open())
    if args.finalize:
        finalize(args, ops.spatial_types(cfg))
        return
    for split in args.split or ["train", "val"]:
        render_shard(args, cfg, split)


if __name__ == "__main__":
    main()
