#!/usr/bin/env python3
"""Phase 2.2-2.3: GoPro subsampling, internal de-duplication and test/CDD-11 leakage screening.

Conservative rule: a pool image is DROPPED if it matches any test GT or any CDD-11 image by
  (a) 32x32 thumbnail NCC >= --ncc, or (b) dHash Hamming <= --ham (found via 16-bit LSH bands).
No manual whitelist: false positives only cost a few pool images.
Outputs: sources/pool_screened.jsonl, sources/screen_report.json, sources/leakage_pairs.jsonl,
         sources/leakage_contact_sheet.png
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PRIORITY = ["div2k", "flickr2k", "dpdd", "gopro", "bsd400", "wed", "lolv1", "ots", "rain13k", "snow100k"]


def popcount64(x):
    x = x.astype(np.uint64)
    out = np.zeros(x.shape, np.uint8)
    for shift in range(0, 64, 8):
        out += POP8[((x >> np.uint64(shift)) & np.uint64(255)).astype(np.uint8)]
    return out


POP8 = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def lsh_pairs(hashes_a, idx_a, hashes_b=None, idx_b=None, max_bucket=4000):
    """Candidate pairs sharing any 16-bit band (guarantees all pairs with Hamming <= 3)."""
    pairs = set()
    for band in range(4):
        key = lambda h: (h >> np.uint64(16 * band)) & np.uint64(0xFFFF)
        ka = key(hashes_a)
        buckets = defaultdict(list)
        for i, k in zip(idx_a, ka.tolist()):
            buckets[k].append(i)
        if hashes_b is None:
            for members in buckets.values():
                if 1 < len(members) <= max_bucket:
                    for x in range(len(members)):
                        for y in range(x + 1, len(members)):
                            pairs.add((members[x], members[y]))
        else:
            for j, k in zip(idx_b, key(hashes_b).tolist()):
                for i in buckets.get(k, [])[:max_bucket]:
                    pairs.add((i, j))
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1"))
    parser.add_argument("--ncc", type=float, default=0.93)
    parser.add_argument("--ham", type=int, default=4)
    parser.add_argument("--dup-ncc", type=float, default=0.95)
    parser.add_argument("--gopro-stride", type=int, default=10)
    args = parser.parse_args()
    src = args.root / "sources"
    rows = [json.loads(l) for l in (src / "inventory.jsonl").open()]
    thumbs = np.load(src / "thumbs.npy").astype(np.float32)
    dh = np.load(src / "dhash.npy")
    report = {"thresholds": {"ncc": args.ncc, "ham": args.ham, "dup_ncc": args.dup_ncc}}
    pool = [i for i, r in enumerate(rows) if r["role"] == "pool"]
    ref = np.array([i for i, r in enumerate(rows) if r["role"] in ("test", "cdd")])
    dropped = {}

    # 1) GoPro: consecutive video frames are near-identical scenes -> keep every k-th frame per sequence
    by_seq = defaultdict(list)
    for i in pool:
        if rows[i]["dataset"] == "gopro":
            by_seq[rows[i]["seq"]].append(i)
    for members in by_seq.values():
        for n, i in enumerate(sorted(members, key=lambda i: rows[i]["frame"])):
            if n % args.gopro_stride:
                dropped[i] = "gopro_subsample"
    pool = [i for i in pool if i not in dropped]

    # 2) exact duplicates (decoded pixels) inside the pool
    rank = lambda i: (PRIORITY.index(rows[i]["dataset"]), rows[i]["path"])
    by_md5 = defaultdict(list)
    for i in pool:
        by_md5[rows[i]["pixel_md5"]].append(i)
    for members in by_md5.values():
        for i in sorted(members, key=rank)[1:]:
            dropped[i] = "exact_duplicate"
    pool = [i for i in pool if i not in dropped]

    # 3) near duplicates inside the pool (LSH dHash <= 3 and thumbnail NCC >= dup_ncc), union-find
    parent = {i: i for i in pool}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    pool_arr = np.array(pool)
    cand = lsh_pairs(dh[pool_arr], pool)
    near = 0
    for a, b in cand:
        if popcount64(np.array([dh[a] ^ dh[b]]))[0] <= 3 and float(thumbs[a] @ thumbs[b]) / 1024 >= args.dup_ncc:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
                near += 1
    groups = defaultdict(list)
    for i in pool:
        groups[find(i)].append(i)
    for members in groups.values():
        for i in sorted(members, key=rank)[1:]:
            dropped[i] = "near_duplicate"
    pool = [i for i in pool if i not in dropped]
    report["near_duplicate_merges"] = near

    # 4) leakage vs every test GT and all CDD-11 images
    pool_arr = np.array(pool)
    best_ncc = np.full(len(pool), -1.0, np.float32)
    best_ref = np.zeros(len(pool), np.int64)
    ref_thumbs = thumbs[ref]
    for start in range(0, len(pool), 4096):
        block = thumbs[pool_arr[start:start + 4096]] @ ref_thumbs.T / 1024.0
        best_ncc[start:start + len(block)] = block.max(1)
        best_ref[start:start + len(block)] = ref[block.argmax(1)]
    leak_pairs = []
    for k, i in enumerate(pool):
        if best_ncc[k] >= args.ncc:
            leak_pairs.append((i, int(best_ref[k]), float(best_ncc[k]), None))
    ham_pairs = lsh_pairs(dh[pool_arr], pool, dh[ref], ref.tolist())
    pos = {i: k for k, i in enumerate(pool)}
    for i, j in ham_pairs:
        h = int(popcount64(np.array([dh[i] ^ dh[j]]))[0])
        if h <= args.ham:
            leak_pairs.append((i, j, float(thumbs[i] @ thumbs[j] / 1024.0), h))
    leak_by_pool = {}
    for i, j, ncc, h in leak_pairs:
        if i not in leak_by_pool or ncc > leak_by_pool[i][2]:
            leak_by_pool[i] = (i, j, ncc, h)
    for i in leak_by_pool:
        dropped[i] = "test_or_cdd_match"
    pool = [i for i in pool if i not in dropped]

    with (src / "leakage_pairs.jsonl").open("w") as handle:
        for i, j, ncc, h in sorted(leak_by_pool.values(), key=lambda t: -t[2]):
            handle.write(json.dumps({"pool": rows[i]["path"], "pool_dataset": rows[i]["dataset"], "ref": rows[j]["path"],
                                     "ref_dataset": rows[j]["dataset"], "ncc": round(ncc, 4), "hamming": h}) + "\n")
    tiles = []
    for i, j, ncc, h in sorted(leak_by_pool.values(), key=lambda t: -t[2])[:24]:
        a = cv2.resize(cv2.imread(rows[i]["path"]), (240, 160))
        b = cv2.resize(cv2.imread(rows[j]["path"]), (240, 160))
        tile = np.hstack([a, np.full((160, 6, 3), 255, np.uint8), b])
        cv2.putText(tile, f"{ncc:.3f} h={h}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(tile)
    if tiles:
        cv2.imwrite(str(src / "leakage_contact_sheet.png"), np.vstack(tiles))

    with (src / "pool_screened.jsonl").open("w") as handle:
        for i in pool:
            handle.write(json.dumps(rows[i], sort_keys=True) + "\n")
    per =defaultdict(lambda: defaultdict(int))
    for i, reason in dropped.items():
        per[rows[i]["dataset"]][reason] += 1
    kept = defaultdict(int)
    for i in pool:
        kept[rows[i]["dataset"]] += 1
    ref_hits = defaultdict(int)
    for i, j, ncc, h in leak_by_pool.values():
        ref_hits[f"{rows[i]['dataset']}->{rows[j]['dataset']}"] += 1
    report.update({"kept_per_dataset": dict(kept), "dropped_per_dataset": {k: dict(v) for k, v in per.items()},
                   "leak_matches_by_pair": dict(ref_hits), "kept_total": len(pool)})
    (src / "screen_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
