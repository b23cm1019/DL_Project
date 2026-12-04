#!/usr/bin/env python3
"""Phase 2.1: decode-audit every candidate clean image, every test GT and all CDD-11 images.

Writes ${ROOT}/sources/inventory.jsonl (one row per image, fixed order) and
${ROOT}/sources/thumbs.npy (N x 1024 float16, zero-mean/unit-std 32x32 gray thumbnails)
and dhash.npy (N uint64). Rows: id, dataset, role (pool|test|cdd), tier (HQ|web|-), split,
path, width, height, pixel_md5, seq (GoPro sequence) and frame.
"""
import argparse
import hashlib
import json
import re
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

STD = Path("/scratch/p26cs0003/krish/datasets/standard")
CDD = Path("/scratch/p26cs0003/krish/datasets/CDD11")
EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# (dataset, role, tier, root, filter)
POOL = [
    ("bsd400", "HQ", STD / "DFWB/BSD400", None),
    ("div2k", "HQ", STD / "DFWB/DIV2K", lambda p: int(p.stem) <= 800),
    ("flickr2k", "HQ", STD / "DFWB/Flickr2K", None),
    ("wed", "HQ", STD / "DFWB/WED", None),
    ("gopro", "HQ", STD / "GoPro/train/target", None),
    ("dpdd", "HQ", STD / "DPDD/train/target", None),
    ("lolv1", "HQ", STD / "LOLv1/our485/high", None),
    ("ots", "web", STD / "OTS/clear", None),
    ("rain13k", "web", STD / "Rain13K/train/target", None),
    ("snow100k", "web", STD / "Snow100K/train/gt", None),
]
TEST = [
    ("div2k_valid", STD / "DFWB/DIV2K", lambda p: int(p.stem) > 800),
    ("denoise_tests", STD / "test/denoise", None),
    ("rain_tests", STD / "test/rain", lambda p: p.parent.name == "target"),
    ("gopro_test", STD / "test/GoPro/target", None),
    ("dpdd_test", STD / "test/DPDD/target", None),
    ("sots_outdoor", STD / "test/SOTS_outdoor/gt", None),
    ("csd_test", STD / "test/CSD", lambda p: p.parent.name.lower() == "gt"),
    ("snow100k_test", STD / "test/Snow100K_test2000", lambda p: p.parent.name.lower() == "gt"),
    ("snow100k_test_L", STD / "test/Snow100K_raw", lambda p: p.parent.name.lower() == "gt"),
    ("lol_eval15", STD / "LOLv1/eval15/high", None),
]
CDD_SETS = [("cdd11_train_clear", CDD / "train/CDD-11_train/clear"), ("cdd11_test_clear", CDD / "test/clear")]


def files(root, keep):
    if not root.exists():
        return []
    out = [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in EXT and not p.name.startswith("._")]
    return [p for p in out if keep is None or keep(p)]


def inspect(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = int(np.packbits((small[:, 1:] > small[:, :-1]).flatten()).view(">u8")[0])
    thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
    return (image.shape[1], image.shape[0], hashlib.md5(image.tobytes()).hexdigest(), dhash, thumb.astype(np.float16))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    out = args.root / "sources"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, tier, root, keep in POOL:
        for p in files(root, keep):
            row = {"dataset": name, "role": "pool", "tier": tier, "path": str(p)}
            if name == "gopro":
                m = re.match(r"(.+)-(\d+)$", p.stem)
                row["seq"], row["frame"] = (m.group(1), int(m.group(2))) if m else (p.stem, 0)
            rows.append(row)
    for name, root, keep in TEST:
        rows += [{"dataset": name, "role": "test", "tier": "-", "path": str(p)} for p in files(root, keep)]
    for name, root in CDD_SETS:
        rows += [{"dataset": name, "role": "cdd", "tier": "-", "path": str(p)} for p in files(root, None)]
    with Pool(args.workers) as pool:
        results = pool.map(inspect, [r["path"] for r in rows], chunksize=64)
    bad = [r["path"] for r, res in zip(rows, results) if res is None]
    keep_rows, thumbs, hashes = [], [], []
    for r, res in zip(rows, results):
        if res is None:
            continue
        r["width"], r["height"], r["pixel_md5"] = res[0], res[1], res[2]
        r["id"] = f"{r['dataset']}/{Path(r['path']).relative_to(Path(r['path']).parents[1]).as_posix()}"
        keep_rows.append(r)
        hashes.append(res[3])
        thumbs.append(res[4])
    with (out / "inventory.jsonl").open("w") as handle:
        for r in keep_rows:
            handle.write(json.dumps(r, sort_keys=True) + "\n")
    np.save(out / "thumbs.npy", np.stack(thumbs))
    np.save(out / "dhash.npy", np.array(hashes, dtype=np.uint64))
    counts = {}
    for r in keep_rows:
        counts[r["dataset"]] = counts.get(r["dataset"], 0) + 1
    summary = {"rows": len(keep_rows), "unreadable": bad, "per_dataset": counts}
    (out / "inventory_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if bad:
        raise SystemExit(f"{len(bad)} unreadable images (listed in inventory_summary.json)")


if __name__ == "__main__":
    main()
