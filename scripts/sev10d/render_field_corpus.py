#!/usr/bin/env python3
"""Offline Stream B FIELD corpus for the Stage 2 field replay (2026-12-30; design D1-D8 in
options/sev10d/stage2_cdd_restormer_enctap_cutmix_field.yml).

For every Stream B record with at least one spatial type (low / haze / rain / snow), render `--per_record`
patches of the same scene in which 1 type (70 %) or 2 types (30 %, independent masks) have a spatially varying
severity (sev10d/fields.py). Bin pairs: 70 % two severity bins drawn evenly from 1-2 / 1-3 / 2-3, 30 % a bin and
0 (the type fades out). Every other type keeps the record's stored parameters. Each patch is P x P (P = 192, or
the largest multiple of 8 that fits, >= 128) rendered on a window with a `--margin` px border (blur / guided
filter / depth-blur support) and cut out.

Stored per patch (one append-only pack per shard, PNG + zlib blobs as in render_maps.py):
  lq, gt        uint8 RGB P x P
  strength      uint8 [5, P/8, P/8] visible strength per cell, channels ops.SPATIAL_TYPES (ops.cell_maps)
  weights       uint8 [4, P/8, P/8] cell mean of each field type's mask m, channels fields.FIELD_TYPES
                (m = 1 <-> bin b1); used for the snow labels, whose strength does not separate the bins
Manifest rows: <out>/parts/<split>.part_<shard>.jsonl, merged by --finalize into <out>/<split>.jsonl.

  python scripts/sev10d/render_field_corpus.py --out /scratch/p24cs0203/sev10d_fields --shard-index 0 --num-shards 32
  python scripts/sev10d/render_field_corpus.py --out ... --finalize
  python scripts/sev10d/render_field_corpus.py --out ... --preview 24     # PNG panels for a visual check
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sev10d import fields, ops  # noqa: E402
from sev10d.assets import SnowMaskBank, scene_assets  # noqa: E402
from sev10d.pack import PackReader, PackWriter, remap  # noqa: E402
from sev10d.types import TYPES  # noqa: E402

PAIRS = ((1, 2), (1, 3), (2, 3))


def seed_of(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16)


def plan_field(row, rng, args):
    cand = [t for t in fields.FIELD_TYPES if t in row["active_degradations"]]
    k = 2 if len(cand) >= 2 and rng.random() < args.two_type_prob else 1
    chosen = [cand[i] for i in sorted(rng.choice(len(cand), size=k, replace=False))]
    spec = {}
    for t in chosen:
        if rng.random() < args.to_zero_prob:
            b = int(rng.integers(1, 4))
            b0, b1 = (0, b) if rng.random() < 0.5 else (b, 0)
        else:
            b0, b1 = PAIRS[int(rng.integers(len(PAIRS)))]
            if rng.random() < 0.5:
                b0, b1 = b1, b0
        spec[t] = {"b0": b0, "b1": b1}
    return spec


def render_one(row, k, clean, sa, bank, cfg, args):
    """Returns (lq u8, gt u8, strength cells u8, weight cells u8, meta) or None if the image is too small."""
    rng = np.random.default_rng(seed_of(row["plan_id"], "field", k))
    H, W = clean.shape[:2]
    P = min(args.patch, (min(H, W) // ops.MAP_CELL) * ops.MAP_CELL)
    if P < args.min_patch:
        return None
    top, left = int(rng.integers(0, H - P + 1)), int(rng.integers(0, W - P + 1))
    y0, y1 = max(0, top - args.margin), min(H, top + P + args.margin)
    x0, x1 = max(0, left - args.margin), min(W, left + P + args.margin)
    win = (slice(y0, y1), slice(x0, x1))
    assets = {"light": sa["light"][win], "snow_mask": bank}
    if "depth" in sa:
        assets["depth"] = sa["depth"][win]
    spec = plan_field(row, rng, args)
    for t in spec:
        m, fam = fields.sample_mask(y1 - y0, x1 - x0, rng, crop=args.crop)
        spec[t].update({"mask": m, "family": fam})
    base_bins = {t: b for t, b in zip(TYPES, row["severity_bins"]) if b > 0}
    image, maps = fields.render_field(clean[win], assets, row["active_degradations"], row["rendering_parameters"],
                                      base_bins, spec, rng, cfg)
    oy, ox = top - y0, left - x0
    cut = (slice(oy, oy + P), slice(ox, ox + P))
    strength = ops.cell_maps({t: v[cut] for t, v in maps.items()}, (P, P))
    weights = np.zeros((len(fields.FIELD_TYPES), P // ops.MAP_CELL, P // ops.MAP_CELL), np.uint8)
    for t, f in spec.items():
        weights[fields.FIELD_TYPES.index(t)] = np.round(ops.pool_map(f["mask"][cut], "mean") * 255.0).astype(np.uint8)
    meta = {"window": [top, left, P], "render_seed": seed_of(row["plan_id"], "field", k),
            "field": {t: {"b0": f["b0"], "b1": f["b1"], "family": f["family"]} for t, f in spec.items()}}
    return ops.to_uint8(image[cut]), ops.to_uint8(clean[win][cut]), strength, weights, meta


def load_inputs(args):
    cfg = yaml.safe_load(args.bins.open())
    assets = {}
    for line in (args.root / "assets/source_assets.jsonl").open():
        rec = json.loads(line)
        assets[rec["scene_id"]] = rec
    return cfg, assets, SnowMaskBank(args.root / "assets")


def eligible(rows):
    return [r for r in rows if any(t in r["active_degradations"] for t in fields.FIELD_TYPES)]


def render_shard(args, split):
    out = Path(remap(str(args.out)))
    pack_path = out / "packs" / f"{split}_{args.shard_index:03d}.pack"
    part = out / "parts" / f"{split}.part_{args.shard_index:03d}.jsonl"
    if pack_path.is_file() and part.is_file():
        print(json.dumps({"split": split, "shard": args.shard_index, "status": "complete, skipped"}), flush=True)
        return
    cfg, assets, bank = load_inputs(args)
    rows = eligible([json.loads(l) for l in (args.root / "data/manifests" / f"{split}.jsonl").open()])
    rows = [r for n, r in enumerate(rows) if n % args.num_shards == args.shard_index]
    rows.sort(key=lambda r: (r["scene_id"], r["plan_id"]))
    if args.limit:
        rows = rows[:args.limit]
    part.parent.mkdir(parents=True, exist_ok=True)
    pack_path.parent.mkdir(parents=True, exist_ok=True)
    writer = PackWriter(pack_path)
    records, cached_id, clean, sa = [], None, None, None
    skipped, start = 0, time.time()
    for n, row in enumerate(rows, 1):
        if row["scene_id"] != cached_id:
            clean, sa = scene_assets(assets[row["scene_id"]], bank)
            cached_id = row["scene_id"]
        for k in range(args.per_record):
            res = render_one(row, k, clean, sa, bank, cfg, args)
            if res is None:
                skipped += 1
                continue
            lq, gt, strength, weights, meta = res
            ref = lambda pair: [str(pack_path.resolve()), *pair]  # noqa: E731
            rec = {"field_id": f"{row['plan_id']}_f{k}", "plan_id": row["plan_id"], "scene_id": row["scene_id"],
                   "split": split, "composition": row["composition"],
                   "active_degradations": row["active_degradations"], "severity_bins": row["severity_bins"],
                   "label_mask": row["label_mask"], "lq": ref(writer.add_png(lq)), "gt": ref(writer.add_png(gt)),
                   "strength": ref(writer.add_bytes(zlib.compress(strength.tobytes(), 6))),
                   "strength_shape": list(strength.shape),
                   "weights": ref(writer.add_bytes(zlib.compress(weights.tobytes(), 6))),
                   "weights_shape": list(weights.shape), **meta}
            records.append(rec)
        if n % 500 == 0 or n == len(rows):
            print(json.dumps({"split": split, "shard": args.shard_index, "done": n, "of": len(rows),
                              "skipped_small": skipped, "rec_per_s": round(n / (time.time() - start), 2)}), flush=True)
    writer.close()
    tmp = part.with_name(part.name + ".partial")
    with tmp.open("w") as handle:
        for rec in records:
            handle.write(json.dumps(rec, sort_keys=True) + "\n")
    os.replace(tmp, part)


def finalize(args):
    out = Path(remap(str(args.out)))
    audit = {"schema": "sev10d_fields_v1", "args": {k: str(v) for k, v in vars(args).items()}, "splits": {}}
    reader = PackReader()
    for split in ("train", "val"):
        parts = sorted((out / "parts").glob(f"{split}.part_*.jsonl"))
        if not parts:
            continue
        if len(parts) != args.num_shards:
            raise AssertionError(f"{split}: {len(parts)} parts, expected --num-shards {args.num_shards}")
        recs = [json.loads(l) for p in parts for l in p.open()]
        recs.sort(key=lambda r: r["field_id"])
        with (out / f"{split}.jsonl").open("w") as handle:
            for r in recs:
                handle.write(json.dumps(r, sort_keys=True) + "\n")
        fam, typ, pair, ntyp = Counter(), Counter(), Counter(), Counter()
        varied = []
        for r in recs:
            ntyp[len(r["field"])] += 1
            for t, f in r["field"].items():
                fam[f["family"]] += 1
                typ[t] += 1
                pair["-".join(map(str, sorted((f["b0"], f["b1"]))))] += 1
        for r in recs[::max(1, len(recs) // 1000)]:          # does the mask actually vary inside the patch?
            w = np.frombuffer(zlib.decompress(reader.read_bytes(*r["weights"])), np.uint8).reshape(r["weights_shape"])
            for t in r["field"]:
                c = w[fields.FIELD_TYPES.index(t)].astype(np.float32) / 255
                varied.append(float(c.max() - c.min()))
        audit["splits"][split] = {"patches": len(recs), "field_types_per_patch": dict(ntyp), "families": dict(fam),
                                  "types": dict(typ), "bin_pairs": dict(pair),
                                  "mask_range_in_patch_median": round(float(np.median(varied)), 3) if varied else None}
    (out / "fields_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


def preview(args):
    """PNG panels: gt | lq | per field type (mask m, visible strength) for the first N patches of a split."""
    out = Path(remap(str(args.out)))
    man = out / f"{args.split[0] if args.split else 'train'}.jsonl"
    if not man.is_file():
        man = sorted((out / "parts").glob("*.jsonl"))[0]
    reader = PackReader()
    dst = out / "preview"
    dst.mkdir(parents=True, exist_ok=True)
    for n, line in enumerate(man.open()):
        if n >= args.preview:
            break
        r = json.loads(line)
        gt, lq = reader.read(r["gt"]), reader.read(r["lq"])
        P = gt.shape[0]
        s = np.frombuffer(zlib.decompress(reader.read_bytes(*r["strength"])), np.uint8).reshape(r["strength_shape"])
        w = np.frombuffer(zlib.decompress(reader.read_bytes(*r["weights"])), np.uint8).reshape(r["weights_shape"])
        tiles = [gt, lq]
        for t in r["field"]:
            for cells in (w[fields.FIELD_TYPES.index(t)], s[ops.SPATIAL_TYPES.index(t)]):
                g = cv2.resize(cells, (P, P), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255
                tiles.append(np.repeat(g[:, :, None], 3, axis=2))
        panel = np.concatenate(tiles, axis=1)
        name = f"{n:03d}_{r['field_id']}_" + "_".join(f"{t}{f['b0']}to{f['b1']}-{f['family']}" for t, f in r["field"].items())
        cv2.imwrite(str(dst / f"{name}.png"), cv2.cvtColor(ops.to_uint8(panel), cv2.COLOR_RGB2BGR))
    print(f"wrote {min(args.preview, n + 1)} panels to {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1"), help="Sev10D corpus root (read only)")
    ap.add_argument("--bins", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1/calibration/severity_bins_v1_calibrated.yml"))
    ap.add_argument("--out", type=Path, required=True, help="field corpus root (packs/, parts/, <split>.jsonl)")
    ap.add_argument("--split", action="append", default=None)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="pilot: first N records of the shard")
    ap.add_argument("--per_record", type=int, default=1)
    ap.add_argument("--patch", type=int, default=192)
    ap.add_argument("--min_patch", type=int, default=128)
    ap.add_argument("--margin", type=int, default=48)
    ap.add_argument("--crop", type=int, default=128, help="training crop the mask shapes are sized for")
    ap.add_argument("--two_type_prob", type=float, default=0.3)
    ap.add_argument("--to_zero_prob", type=float, default=0.3)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--preview", type=int, default=0)
    args = ap.parse_args()
    if args.finalize:
        return finalize(args)
    if args.preview:
        return preview(args)
    for split in args.split or ["train", "val"]:
        render_shard(args, split)


if __name__ == "__main__":
    main()
