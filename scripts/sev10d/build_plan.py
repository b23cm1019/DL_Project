#!/usr/bin/env python3
"""Phase 6: exact, source-disjoint Stream B render plan over the 141 Sev10D compositions.

* per-k totals from K_SHARES, split evenly over the mixes of that k (largest remainder)
* most-constrained-first assignment: a mix goes to the eligible scenes with the lowest load,
  never twice to the same scene, subject to per-tier caps
* severity: k <= 3 cycles uniformly over all 3^k joint states; k >= 4 draws bins independently
  with at most SEVERE_CAP_MAX types at bin 3; mosaic is presence-only (bin 1)
* label_mask: a type is unknown only when it is NOT applied and the scene lists it in absent_unknown
"""
import argparse
import hashlib
import itertools
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sev10d.types import (TYPES, K_SHARES, SEVERE_CAP_K, SEVERE_CAP_MAX, PRESENCE_ONLY,  # noqa: E402
                          all_mixes, mix_name)


def split_counts(total, keys, weights=None):
    weights = weights or [1] * len(keys)
    raw = [total * w / sum(weights) for w in weights]
    base = [int(x) for x in raw]
    order = sorted(range(len(keys)), key=lambda i: -(raw[i] - base[i]))
    for i in order[:total - sum(base)]:
        base[i] += 1
    return dict(zip(keys, base))


def assign(scenes, mixes, counts, caps, rng):
    loads = np.zeros(len(scenes), np.int64)
    cap = np.array([caps[s["tier"]] for s in scenes])
    allowed = [set(s["allowed"]) for s in scenes]
    has = [set() for _ in scenes]
    eligible = {m: np.array([i for i, a in enumerate(allowed) if set(m) <= a], np.int64) for m in mixes}
    rows = []
    for m in sorted(mixes, key=lambda m: (len(eligible[m]) / max(counts[m], 1), mix_name(m))):
        need = counts[m]
        if need == 0:
            continue
        cand = np.array([i for i in eligible[m] if loads[i] < cap[i] and m not in has[i]], np.int64)
        if len(cand) < need:
            raise RuntimeError(f"infeasible: mix {mix_name(m)} needs {need}, only {len(cand)} free eligible scenes")
        key = loads[cand] + rng.random(len(cand))
        chosen = cand[np.argpartition(key, need - 1)[:need]]
        for i in chosen:
            loads[i] += 1
            has[i].add(m)
            rows.append((int(i), m))
    return rows, loads


def severities(group, rng):
    """group: list of row dicts sharing one mix; sets row['bins'] (dict type -> bin)."""
    mix = group[0]["mix"]
    ordinal = [t for t in mix if t not in PRESENCE_ONLY]
    if len(mix) <= 3:
        states = list(itertools.product((1, 2, 3), repeat=len(ordinal))) or [()]
        seq = [states[i % len(states)] for i in range(len(group))]
        rng.shuffle(seq)
    else:
        seq = []
        for _ in group:
            while True:
                s = tuple(int(rng.integers(1, 4)) for _ in ordinal)
                if len(mix) < SEVERE_CAP_K or sum(v == 3 for v in s) <= SEVERE_CAP_MAX:
                    break
            seq.append(s)
    for row, s in zip(group, seq):
        bins = dict(zip(ordinal, s))
        bins.update({t: 1 for t in mix if t in PRESENCE_ONLY})
        row["bins"] = bins


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1"))
    parser.add_argument("--train", type=int, default=100000)
    parser.add_argument("--val", type=int, default=6000)
    parser.add_argument("--cap-hq", type=int, default=15)
    parser.add_argument("--cap-web", type=int, default=5)
    # val is small (6k): a lower web cap keeps its dataset mix close to train's
    parser.add_argument("--val-cap-hq", type=int, default=15)
    parser.add_argument("--val-cap-web", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    plans = args.root / "plans"
    if (plans / "summary.json").exists():
        raise FileExistsError("plan exists; plans are frozen provenance")
    plans.mkdir(parents=True, exist_ok=True)
    sources = [json.loads(l) for l in (args.root / "sources/sources_v1.jsonl").open()]
    mixes = all_mixes()
    by_k = defaultdict(list)
    for m in mixes:
        by_k[len(m)].append(m)
    summary = {"schema": "sev10d_plan_v1", "seed": args.seed, "k_shares": K_SHARES,
               "caps": {"train": {"HQ": args.cap_hq, "web": args.cap_web},
                        "val": {"HQ": args.val_cap_hq, "web": args.val_cap_web}}, "splits": {}}
    for split, total in (("train", args.train), ("val", args.val)):
        scenes = [s for s in sources if s["split"] == split]
        k_tot = split_counts(total, sorted(K_SHARES), [K_SHARES[k] for k in sorted(K_SHARES)])
        counts = {}
        for k, mk in by_k.items():
            counts.update(split_counts(k_tot[k], sorted(mk, key=mix_name)))
        rng = np.random.default_rng(int(hashlib.sha256(f"{args.seed}|{split}".encode()).hexdigest()[:15], 16))
        caps = summary["caps"][split]
        assigned, loads = assign(scenes, mixes, counts, caps, rng)
        rows = [{"scene": scenes[i], "mix": m} for i, m in assigned]
        groups = defaultdict(list)
        for r in rows:
            groups[r["mix"]].append(r)
        for m in sorted(groups, key=mix_name):
            severities(groups[m], np.random.default_rng(
                int(hashlib.sha256(f"{args.seed}|sev|{split}|{mix_name(m)}".encode()).hexdigest()[:15], 16)))
        random.Random(f"{args.seed}|order|{split}").shuffle(rows)
        per_scene_idx = Counter()
        out = plans / f"{split}.jsonl"
        with out.open("w") as handle:
            for n, r in enumerate(rows):
                s, m = r["scene"], r["mix"]
                idx = per_scene_idx[s["scene_id"]]
                per_scene_idx[s["scene_id"]] += 1
                bins = [r["bins"].get(t, 0) for t in TYPES]
                mask = [1 if (t in m or t not in s["absent_unknown"]) else 0 for t in TYPES]
                seed = int(hashlib.sha256(f"{args.seed}|{split}|{s['scene_id']}|{idx}".encode()).hexdigest()[:15], 16)
                handle.write(json.dumps({
                    "schema": "sev10d_plan_v1", "plan_id": f"{split}_{n:06d}", "split": split,
                    "scene_id": s["scene_id"], "source_id": s["id"], "dataset": s["dataset"], "tier": s["tier"],
                    "route": s["route"], "composition": mix_name(m), "active_degradations": list(m), "k": len(m),
                    "severity_bins": bins, "label_mask": mask, "render_seed": seed, "scene_render_index": idx,
                    "relative_output_path": f"images/{split}/{split}_{n:06d}.png"}, sort_keys=True) + "\n")
        # ---- audit
        allowed = {s["scene_id"]: set(s["allowed"]) for s in scenes}
        written = [json.loads(l) for l in out.open()]
        comp = Counter(r["composition"] for r in written)
        assert sum(comp.values()) == total, split
        assert all(comp[mix_name(m)] == counts[m] for m in mixes), "per-mix counts"
        assert all(set(r["active_degradations"]) <= allowed[r["scene_id"]] for r in written), "eligibility"
        assert len({(r["scene_id"], r["composition"]) for r in written}) == len(written), "repeat mix on scene"
        marg = Counter(t for r in written for t in r["active_degradations"])
        tiers = defaultdict(list)
        for i, s in enumerate(scenes):
            tiers[f"{s['tier']}_{'outdoor' if 'haze' in s['allowed'] else 'indoor'}"].append(int(loads[i]))
        summary["splits"][split] = {
            "records": len(written), "scenes": len(scenes), "scenes_used": int((loads > 0).sum()),
            "k_hist": dict(sorted(Counter(r["k"] for r in written).items())),
            "type_marginals": {t: marg[t] for t in TYPES},
            "renders_per_scene": {g: {"mean": round(float(np.mean(v)), 2), "max": int(max(v)), "n": len(v)}
                                  for g, v in sorted(tiers.items())},
            "datasets": dict(Counter(r["dataset"] for r in written)),
            "mixes": len(comp)}
    tr = {json.loads(l)["scene_id"] for l in (plans / "train.jsonl").open()}
    va = {json.loads(l)["scene_id"] for l in (plans / "val.jsonl").open()}
    assert not tr & va, "train/val scene overlap"
    summary["source_disjoint"] = True
    summary["sources_sha256"] = hashlib.sha256((args.root / "sources/sources_v1.jsonl").read_bytes()).hexdigest()
    (plans / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
