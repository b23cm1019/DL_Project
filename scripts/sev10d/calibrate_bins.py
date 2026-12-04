#!/usr/bin/env python3
"""Phase 5: calibrate Sev10D severity bins against benchmark TRAIN splits (no test data).

Benchmark input-PSNR(LQ, GT) is measured after resizing both to the working scale (long side <= 720),
the same scale Stream B is rendered at. For each single-knob type with a designated benchmark, a dense
knob sweep gives a median PSNR(knob) curve; bin edges are set where that
curve crosses the benchmark's P90 / P67 / P33 / P10 input PSNR, i.e. bins are the terciles of the
benchmark's central 80% and the benchmark median lies in bin 2.
Sweeps are CONTENT-MATCHED: the knob is applied to the benchmark's own clean (train) images, so the
mapping does not confuse image texture with degradation strength.
Report-only types: low (LOLv1 is far darker than CDD/OneRestore's gamma 2-3; anchors kept),
snow (masks come from Snow100K itself), noise and jpeg (analytic).
"""
import argparse
import copy
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sev10d import ops  # noqa: E402
from sev10d.assets import SnowMaskBank, read_rgb, scene_assets  # noqa: E402

STD = Path("/scratch/p26cs0003/krish/datasets/standard")
MAX_SIDE = 720
# type -> (knob, sweep values, hard bounds, rounding)
KNOBS = {
    "haze": ("beta", np.linspace(0.2, 3.6, 18), (0.2, 3.6), 3),
    "rain": ("level", np.linspace(0.0, 1.0, 21), (0.0, 1.0), 3),
    "motion": ("length", np.arange(5, 66, 4), (5, 65), 0),
    "defocus": ("radius", np.linspace(1.0, 16.0, 16), (1.0, 16.0), 2),
}


def working(img):
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return img


def pair_psnr(job):
    lq_p, gt_p = job
    lq, gt = read_rgb(lq_p), read_rgb(gt_p)
    if lq.shape != gt.shape:
        lq = cv2.resize(lq, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
    return ops.psnr(working(gt), working(lq))


def benchmark_pairs(seed, n, ots_depth):
    rng = random.Random(seed)

    def sample(pairs):
        pairs = sorted(pairs)
        rng.shuffle(pairs)
        return pairs[:n]
    # haze pairs are restricted to OTS scenes that are Stream B sources (they have a DPT depth asset)
    ots = [(str(p), str(STD / "OTS/clear" / (p.name.split("_")[0] + ".jpg"))) for p in (STD / "OTS/hazy").glob("*.jpg")
           if p.name.split("_")[0] + ".jpg" in ots_depth]
    pairs = {
        "haze:OTS": sample(ots),
        "rain:Rain13K": sample([(str(p), str(STD / "Rain13K/train/target" / p.name)) for p in (STD / "Rain13K/train/input").glob("*")]),
        "rain:RainTrainL": sample([(str(p), str(STD / "RainTrainL/target" / p.name.replace("rain-", "norain-")))
                                    for p in (STD / "RainTrainL/input").glob("*.png")]),
        "motion:GoPro": sample([(str(p), str(STD / "GoPro/train/target" / p.name)) for p in (STD / "GoPro/train/input").glob("*.png")]),
        "defocus:DPDD": sample([(str(p), str(STD / "DPDD/train/target" / p.name)) for p in (STD / "DPDD/train/inputC").glob("*.png")]),
        "low:LOLv1": sample([(str(p), str(STD / "LOLv1/our485/high" / p.name)) for p in (STD / "LOLv1/our485/low").glob("*.png")]),
        "snow:Snow100K": sample([(str(p), str(STD / "Snow100K/train/gt" / p.name)) for p in (STD / "Snow100K/train_syn/synthetic").glob("*")]),
    }
    return {k: [pr for pr in v if Path(pr[1]).is_file()] for k, v in pairs.items()}


_BANK = {}


def gt_job(job):
    """Content-matched sweep: apply one knob value to a benchmark's own clean image (working scale)."""
    kind, knob, value, gt_path, depth_ref, cfg, seed = job
    gt = working(read_rgb(gt_path))
    sa = {"light": cv2.GaussianBlur(gt.max(axis=2), (0, 0), 3.0).clip(1e-3, 1.0), "snow_mask": None}
    if depth_ref is not None:
        from sev10d.assets import read_gray
        sa["depth"] = cv2.resize(read_gray(depth_ref), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
    c = copy.deepcopy(cfg)
    b = value if knob is None else 1
    if knob is not None:
        c["types"][kind]["bins"] = {1: {knob: [float(value), float(value)]}}
    out, _ = ops.render(gt, (kind,), {kind: b}, np.random.default_rng(seed), c, sa)
    return ops.psnr(gt, ops.to_uint8(out).astype(np.float32) / 255.0)


def render_job(job):
    kind, knob, value, b, rec, root, cfg, seed = job
    bank = _BANK.setdefault(root, SnowMaskBank(Path(root) / "assets")) if root not in _BANK else _BANK[root]
    clean, sa = scene_assets(rec, bank)
    c = copy.deepcopy(cfg)
    if value is not None:
        c["types"][kind]["bins"] = {1: {knob: [float(value), float(value)]}}
        b = 1
    out, _ = ops.render(clean, (kind,), {kind: b}, np.random.default_rng(seed), c, sa)
    return ops.psnr(clean, ops.to_uint8(out).astype(np.float32) / 255.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1"))
    parser.add_argument("--bins", type=Path, default=Path(__file__).resolve().parents[2] / "options/sev10d/severity_bins_v1.yml")
    parser.add_argument("--scenes", type=int, default=48)
    parser.add_argument("--bench-n", type=int, default=600)
    parser.add_argument("--sweep-images", type=int, default=80)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    out_dir = args.root / "calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.bins.open())
    sources = {json.loads(l)["scene_id"]: json.loads(l) for l in (args.root / "sources/sources_v1.jsonl").open()}
    # assets cover a superset of the frozen pool (scenes later dropped by the Snow100K cap): keep pool scenes only
    assets = [a for a in (json.loads(l) for l in (args.root / "assets/source_assets.jsonl").open()) if a["scene_id"] in sources]
    val_hq = sorted([a for a in assets if sources[a["scene_id"]]["split"] == "val" and sources[a["scene_id"]]["tier"] == "HQ"
                     and a["depth"]], key=lambda a: a["scene_id"])
    random.Random(f"{args.seed}|calib").shuffle(val_hq)
    scenes = val_hq[:args.scenes]

    ots_depth = {}
    for a in assets:
        src = sources[a["scene_id"]]
        if src["dataset"] == "ots" and a["depth"]:
            ots_depth[Path(src["path"]).name] = a["depth"]
    all_pairs = benchmark_pairs(args.seed, args.bench_n, ots_depth)
    with Pool(args.workers) as pool:
        bench = {}
        for name, pairs in all_pairs.items():
            vals = np.array(pool.map(pair_psnr, pairs, chunksize=8))
            bench[name] = {"n": len(vals), **{f"p{q}": float(np.percentile(vals, q)) for q in (10, 25, 33, 50, 67, 75, 90)}}
            print(json.dumps({"benchmark": name, **bench[name]}), flush=True)

        calibrated = copy.deepcopy(cfg)
        calibrated["version"] = "v1-calibrated"
        report = {"benchmarks": bench, "types": {}}
        designated = {"haze": "haze:OTS", "rain": "rain:Rain13K", "motion": "motion:GoPro", "defocus": "defocus:DPDD"}
        sweep_gts = {}
        for kind, name in designated.items():
            gts = []
            for lq, gt in all_pairs[name]:
                if gt not in gts:
                    gts.append(gt)
            sweep_gts[kind] = gts[:args.sweep_images]
        depth_of = lambda kind, gt: ots_depth.get(Path(gt).name) if kind == "haze" else None
        for kind, (knob, values, bounds, nd) in KNOBS.items():
            gts = sweep_gts[kind]
            jobs = [(kind, knob, v, g, depth_of(kind, g), cfg, args.seed + i) for v in values for i, g in enumerate(gts)]
            psnrs = np.array(pool.map(gt_job, jobs, chunksize=4)).reshape(len(values), len(gts))
            curve = np.median(psnrs, axis=1)
            curve_mono = np.minimum.accumulate(curve)                # enforce non-increasing in the knob
            b = bench[designated[kind]]
            targets = [b["p90"], b["p67"], b["p33"], b["p10"]]       # mild -> severe

            def knob_at(target):
                if target >= curve_mono[0]:
                    return float(values[0])
                if target <= curve_mono[-1]:
                    return float(values[-1])
                return float(np.interp(-target, -curve_mono, values))
            edges = [round(min(max(knob_at(t), bounds[0]), bounds[1]), nd) for t in targets]
            for i in range(1, 4):                                    # strictly increasing edges
                if edges[i] <= edges[i - 1]:
                    edges[i] = round(edges[i - 1] + (values[1] - values[0]) / 2, nd)
            if nd == 0:
                edges = [int(e) for e in edges]
            calibrated["types"][kind]["bins"] = {i + 1: {knob: [edges[i], edges[i + 1]]} for i in range(3)}
            report["types"][kind] = {"benchmark": designated[kind], "knob": knob, "edges": edges, "sweep_images": len(gts),
                                     "sweep": {"values": [float(v) for v in values], "median_psnr": [float(c) for c in curve]},
                                     "start_bins": cfg["types"][kind]["bins"]}
            print(json.dumps({"type": kind, "edges": edges, "targets": targets}), flush=True)

        # per-bin verification with the calibrated table (all ordinal types)
        for kind in ("low", "haze", "rain", "snow", "noise", "motion", "defocus", "jpeg", "inpaint"):
            per_bin = {}
            for bb in (1, 2, 3):
                jobs = [(kind, None, None, bb, s, str(args.root), calibrated, args.seed + 1000 + i) for i, s in enumerate(scenes)]
                vals = np.array(pool.map(render_job, jobs, chunksize=4))
                per_bin[bb] = {"p10": float(np.percentile(vals, 10)), "median": float(np.median(vals)),
                               "p90": float(np.percentile(vals, 90))}
            report["types"].setdefault(kind, {})["calibrated_per_bin_psnr_val_scenes"] = per_bin
            if kind in designated:
                matched = {}
                for bb in (1, 2, 3):
                    jobs = [(kind, None, bb, g, depth_of(kind, g), calibrated, args.seed + 2000 + i)
                            for i, g in enumerate(sweep_gts[kind])]
                    vals = np.array(pool.map(gt_job, jobs, chunksize=4))
                    matched[bb] = {"p10": float(np.percentile(vals, 10)), "median": float(np.median(vals)),
                                   "p90": float(np.percentile(vals, 90))}
                report["types"][kind]["calibrated_per_bin_psnr_benchmark_gts"] = matched
            meds = [per_bin[bb]["median"] for bb in (1, 2, 3)]
            report["types"][kind]["monotonic"] = bool(meds[0] > meds[1] > meds[2])
            print(json.dumps({"verify": kind, "medians": meds}), flush=True)

    for kind, bname in (("low", "low:LOLv1"), ("snow", "snow:Snow100K")):
        report["types"][kind]["reference_benchmark"] = {bname: bench[bname]}
    report["gate_pass"] = all(v.get("monotonic", True) for v in report["types"].values())
    yaml.safe_dump(calibrated, (out_dir / "severity_bins_v1_calibrated.yml").open("w"), sort_keys=False)
    (out_dir / "calibration_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"gate_pass": report["gate_pass"], "out": str(out_dir / "severity_bins_v1_calibrated.yml")}))


if __name__ == "__main__":
    main()
