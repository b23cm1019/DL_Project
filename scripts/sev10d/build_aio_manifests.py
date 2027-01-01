#!/usr/bin/env python3
"""Manifests of the standard 3D / 5D all-in-one benchmarks (AirNet -> PromptIR -> AdaIR protocol) for our three stages.

Training sources and per-epoch repeats are AdaIR's (utils/dataset_utils.py), used as published (no image removed):
  noise  BSD400 + WED, 5,144 images, sigma 15 / 25 / 50 each   repeat 3     (3D, 5D)
  rain   RainTrainL, 200 pairs                                 repeat 120   (3D, 5D)
  haze   RESIDE OTS, 72,135 pairs                              repeat 1     (3D, 5D)
  motion GoPro, 2,103 pairs                                    repeat 5     (5D)
  low    LOL-v1 our485, 485 pairs                              repeat 20    (5D)
Tests: 3D = SOTS-outdoor (500), Rain100L (100), CBSD68 sigma 15 / 25 / 50; 5D = SOTS-outdoor, Rain100L, CBSD68 sigma 25,
GoPro (1,111), LOL-v1 eval15 (15). The table average is the mean over these settings (5 in both).
Outputs in <root>/aio: train_3d / train_5d (Stage 2 'stream A' rows and input of cache_logits.py --train_manifest),
monitor_3d / monitor_5d (20 TRAINING rows per setting, flagged `monitor`: in-training monitoring, never the test sets),
test_3d / test_5d (evaluate_cdd11_full.py --manifest ... --protocol aio), and stage1_streamA: the real / online half of
the restricted Stage 1, i.e. only BSD400 + WED, OTS and RainTrainL images, minus every image flagged as a test-set
near-duplicate (Stage 1 is ours, so it is held to the stricter rule). Paths are this cluster's canonical paths.
--stage1_per_benchmark (3D / 5D rebuild) writes ONLY stage1_streamA_3d / stage1_streamA_5d: each benchmark's own
degradation types on its own training pairs (3D: OTS haze, RainTrainL rain, online noise on BSD400 + WED; 5D: + GoPro
motion, LOL-v1 low light), minus the same test-set near-duplicates; no JPEG / mosaic / inpainting rows.
"""
import argparse
import json
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sev10d.pack import remap  # noqa: E402

STD = Path("/scratch/p26cs0003/krish/datasets/standard")
SIGMAS = (15, 25, 50)
EXPECTED = {"noise": 5144 * 3, "rain": 200, "haze": 72135, "motion": 2103, "low": 485}
EXPECTED_TEST = {"haze": 500, "rain": 100, "noise15": 68, "noise25": 68, "noise50": 68, "motion": 1111, "low": 15}


def files(folder, pattern="*"):
    return [folder / p.name for p in sorted(Path(remap(str(folder))).glob(pattern)) if not p.name.startswith("_")]


def row(kind, dataset, lq, gt, setting=None, repeat=1, sigma=None, name=None):
    setting = setting or kind
    ident = f"{dataset}/{name or Path(lq or gt).stem}" + (f"/s{sigma}" if sigma else "")
    out = {"id": ident, "setting": setting, "stream": "A", "type": kind, "dataset": dataset,
           "lq_path": None if lq is None else str(lq), "gt_path": str(gt),
           "online_op": {"sigma_choice": [sigma]} if sigma else None, "active_degradations": [kind], "repeat": repeat}
    if sigma:
        out["noise_seed"] = zlib.crc32(ident.encode())
    return out


def clean_images():
    return files(STD / "DFWB/BSD400") + files(STD / "DFWB/WED")


def training():
    rows = {k: [] for k in EXPECTED}
    for p in clean_images():
        rows["noise"] += [row("noise", "bsd400_wed", None, p, f"noise{s}", 3, s, f"{p.parent.name}_{p.stem}")
                          for s in SIGMAS]
    for p in files(STD / "RainTrainL/input"):
        rows["rain"].append(row("rain", "raintrainl", p, STD / "RainTrainL/target" / p.name.replace("rain-", "norain-"),
                                repeat=120))
    for p in files(STD / "OTS/hazy", "*.jpg"):
        rows["haze"].append(row("haze", "ots", p, STD / "OTS/clear" / (p.name.split("_")[0] + ".jpg")))
    for p in files(STD / "GoPro/train/input", "*.png"):
        rows["motion"].append(row("motion", "gopro", p, STD / "GoPro/train/target" / p.name, repeat=5))
    for p in files(STD / "LOLv1/our485/low", "*.png"):
        rows["low"].append(row("low", "lolv1", p, STD / "LOLv1/our485/high" / p.name, repeat=20))
    return rows


def testing():
    t = STD / "test"
    rows = {"haze": [row("haze", "sots_outdoor", p, t / "SOTS_outdoor/gt" / (p.name.split("_")[0] + ".png"))
                     for p in files(t / "SOTS_outdoor/hazy")],
            "rain": [row("rain", "rain100l", p, t / "rain/Rain100L/target" / p.name)
                     for p in files(t / "rain/Rain100L/input")],
            "motion": [row("motion", "gopro_test", p, t / "GoPro/target" / p.name) for p in files(t / "GoPro/input")],
            "low": [row("low", "lol_eval15", p, STD / "LOLv1/eval15/high" / p.name)
                    for p in files(STD / "LOLv1/eval15/low")]}
    for s in SIGMAS:
        rows[f"noise{s}"] = [row("noise", "cbsd68", None, p, f"noise{s}", 1, s) for p in files(t / "denoise/CBSD68")]
    return rows


def flag_monitor(rows, per_setting):
    """Evenly spaced rows of every setting, so the monitor covers the whole source."""
    by_setting = {}
    for r in rows:
        by_setting.setdefault(r["setting"], []).append(r)
    chosen = []
    for group in by_setting.values():
        step = max(1, len(group) // per_setting)
        chosen += group[step // 2::step][:per_setting]
    for r in chosen:
        r["monitor"] = True
    return chosen


HELDOUT_SEED = 2027
HELDOUT_EVAL_SETTINGS = {"3d": ("haze", "rain", "noise15", "noise25", "noise50"),
                         "5d": ("haze", "rain", "noise25", "motion", "low")}


def heldout_split(train, flagged):
    """Held-out training images of the 3D / 5D rebuild (and the recipe pilot): excluded from EVERY stage (Stage 1
    stream A, the Stream B render plan, Stage 2, Stage 3) and used only for the per-task held-out curves.
    A clean image is held out with all its rows (all 35 hazy OTS variants of a scene, all sigmas of a noise image,
    every frame of a GoPro sequence). Fixed seed; near-duplicates of test images are never chosen.
      rain   20 of 200 RainTrainL pairs                     eval: all 20
      motion 2 GoPro sequences of 100 frames (200 frames)    eval: every 10th frame (20)
      low    25 of 485 LOL-v1 pairs                          eval: all 25
      haze   200 of 2,061 OTS scenes (7,000 pairs)           eval: one hazy variant per scene (200)
      noise  50 of 4,744 WED images                          eval: sigma 15 / 25 / 50 (3D), sigma 25 (5D)
    """
    import random
    rng = random.Random(HELDOUT_SEED)

    def pick(rows, n, key):
        pool = sorted({key(r) for r in rows if r["gt_path"] not in flagged})
        return set(rng.sample(pool, n))

    gopro_seq = lambda r: Path(r["gt_path"]).name.rsplit("-", 1)[0]
    seq_len = Counter(gopro_seq(r) for r in train["motion"])
    seqs = set(rng.sample(sorted(s for s, n in seq_len.items() if n == 100), 2))
    groups = {"rain": pick(train["rain"], 20, lambda r: r["gt_path"]),
              "motion": {r["gt_path"] for r in train["motion"] if gopro_seq(r) in seqs},
              "low": pick(train["low"], 25, lambda r: r["gt_path"]),
              "haze": pick(train["haze"], 200, lambda r: r["gt_path"]),
              "noise": pick([r for r in train["noise"] if "/WED/" in r["gt_path"]], 50, lambda r: r["gt_path"])}
    eval_ids = {}
    haze_by_scene = {}
    for r in train["haze"]:
        if r["gt_path"] in groups["haze"]:
            haze_by_scene.setdefault(r["gt_path"], []).append(r["id"])
    haze_eval = sorted(rng.choice(sorted(v)) for _, v in sorted(haze_by_scene.items()))
    frames = sorted(r["id"] for r in train["motion"] if r["gt_path"] in groups["motion"])
    for bench, settings in HELDOUT_EVAL_SETTINGS.items():
        ids = list(haze_eval) + [r["id"] for r in train["rain"] if r["gt_path"] in groups["rain"]]
        ids += [r["id"] for r in train["noise"] if r["gt_path"] in groups["noise"] and r["setting"] in settings]
        if bench == "5d":
            ids += frames[5::10] + [r["id"] for r in train["low"] if r["gt_path"] in groups["low"]]
        eval_ids[bench] = sorted(ids)
    return {"seed": HELDOUT_SEED, "gopro_sequences": sorted(seqs),
            "gt_paths": {k: sorted(v) for k, v in groups.items()}, "eval_ids": eval_ids,
            "counts": {k: len(v) for k, v in groups.items()} | {f"eval_{b}": len(v) for b, v in eval_ids.items()}}


def load_heldout(root):
    """Set of held-out clean-image paths (aio/heldout_v2.json, written by --heldout)."""
    data = json.loads((root / "aio/heldout_v2.json").read_text())
    return {p for v in data["gt_paths"].values() for p in v}, data


def split_cache(root, cache_dir, bench):
    """Recipe pilot / rebuild Stage 3: split a Stage 3 cache (cache_logits.py manifests/train_full.jsonl) into
    train_dev.jsonl (every row whose clean image is not held out) and heldout.jsonl (the held-out eval rows, repeat 1).
    A cache made from a --rescale manifest also gets train_dev_orig.jsonl = train_dev without the rescaled rows (`aug`),
    the no-rescaling control of the same cache (the original rows' conditions are the same in both)."""
    held, data = load_heldout(root)
    eval_ids = set(data["eval_ids"][bench])
    src = cache_dir / "manifests/train_full.jsonl"
    dev, ev, orig = [], [], []
    with src.open() as handle:
        for line in handle:
            r = json.loads(line)
            line = line if line.endswith("\n") else line + "\n"
            if r["gt_path"] in held:
                if r.get("aug"):
                    raise ValueError(f"{src}: rescaled row of a held-out image: {r['id']}")
                if r["id"] in eval_ids:
                    ev.append(json.dumps(r | {"repeat": 1}) + "\n")
            else:
                dev.append(line)
                if not r.get("aug"):
                    orig.append(line)
    if len(ev) != len(eval_ids):
        raise ValueError(f"{src}: found {len(ev)} of {len(eval_ids)} held-out eval rows")
    outputs = [("train_dev", dev), ("heldout", ev)] + ([("train_dev_orig", orig)] if len(orig) < len(dev) else [])
    for name, lines in outputs:
        tmp = cache_dir / f"manifests/{name}.jsonl.tmp"
        tmp.write_text("".join(lines))
        tmp.replace(cache_dir / f"manifests/{name}.jsonl")
    summary = {"train_dev_rows": len(dev), "heldout_eval_rows": len(ev),
               "heldout_eval_by_setting": dict(Counter(json.loads(x)["setting"] for x in ev)),
               "train_dev_by_type": dict(Counter(json.loads(x)["type"] for x in dev))}
    if len(orig) < len(dev):
        summary["train_dev_orig_rows"] = len(orig)
        summary["rescaled_rows_by_type"] = dict(Counter(json.loads(x)["type"] for x in dev if json.loads(x).get("aug")))
    print(json.dumps(summary, indent=2))


def heldout_eval_rows(root, bench):
    """aio/heldout_eval_<bench>.jsonl: the held-out eval rows of train_<bench>.jsonl in Stream A format (repeat 1), the
    real-pair validation set (val_a) that scores every rebuild analyzer on the same images (Stage 1 cosine tail vs
    constant LR, v2 vs hybrid Stream B). These images are excluded from every training stage (aio/heldout_v2.json)."""
    _, data = load_heldout(root)
    want = set(data["eval_ids"][bench])
    rows = [json.loads(line) for line in (root / f"aio/train_{bench}.jsonl").open()]
    rows = [{k: v for k, v in r.items() if k not in ("repeat", "monitor")} | {"repeat": 1} for r in rows if r["id"] in want]
    if len(rows) != len(want):
        raise ValueError(f"found {len(rows)} of {len(want)} held-out eval rows in train_{bench}.jsonl")
    dst = root / f"aio/heldout_eval_{bench}.jsonl"
    tmp = dst.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(dst)
    print(json.dumps({str(dst): dict(Counter(r["setting"] for r in rows))}, indent=2))


# Degradation-residual rescaling (3D / 5D Stage 3 augmentation, fixed 2027-01-02 before any result):
# I_a = J + a (I - J) for the degradations that are ADDITIVE in their formation model, i.e. where scaling the residual
# gives another image of the same model at a different strength:
#   rain  O = B + S (Rain100L / RainTrainL streak layer)                -> streak layer a S (clipped to [0, 1] as captured)
#   haze  I = J t + A (1 - t), I - J = (1 - t)(A - J)   (RESIDE OTS)     -> same J, A; 1 - t' = a (1 - t)
# Not applied: motion blur (frame averaging: a residual blend gives ghosting, not a shorter blur), low light (captured
# exposure + sensor noise), noise (its strength sigma is already drawn online in Stage 3).
# K copies per training image, a ~ U[A_LO, A_HI] per copy; every copy gets its own cached condition (cache_logits.py).
RESCALE_K, RESCALE_LO, RESCALE_HI, RESCALE_SEED = 4, 0.6, 1.2, 2027
RESCALE_TYPES = ("rain", "haze")


def _ots_airlight(path):
    """RESIDE OTS hazy file name <scene>_<A>_<beta>.jpg -> A (the global airlight used to synthesise it)."""
    parts = Path(path).stem.split("_")
    return float(parts[1]) if len(parts) == 3 else None


def rescale_residual(clean, degraded, alpha, airlight=None):
    """J + a (I - J) on float images in [0, 1]. a <= 1 is a convex combination of J and I (always a valid image of the
    same model). For haze with a > 1 the extrapolation stops at the airlight (t' >= 0 per pixel and channel); residual
    components with the opposite sign of A - J (compression noise) are not amplified."""
    import numpy as np
    r = degraded - clean
    if alpha <= 1.0 or airlight is None:
        return np.clip(clean + alpha * r, 0.0, 1.0)
    bound = airlight - clean                                  # the largest residual haze can have (t = 0)
    same = np.sign(r) == np.sign(bound)
    scaled = np.where(same, np.sign(r) * np.minimum(np.abs(alpha * r), np.maximum(np.abs(bound), np.abs(r))), r)
    return np.clip(clean + scaled, 0.0, 1.0)


def _rescale_one(job):
    import cv2
    import numpy as np
    src, dst, alpha, airlight = job
    if Path(dst).is_file():
        return dst
    read = lambda p: cv2.imread(remap(p), cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32) / 255.0
    gt, lq = read(src["gt_path"]), read(src["lq_path"])
    if gt.shape != lq.shape:
        raise ValueError(f"{src['id']}: gt {gt.shape} vs lq {lq.shape}")
    out = rescale_residual(gt, lq, alpha, airlight)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(dst).with_suffix(".tmp.png")
    cv2.imwrite(str(tmp), (np.round(out * 255.0)).astype(np.uint8)[:, :, ::-1])
    tmp.replace(dst)
    return dst


def rescale(root, out_dir, workers):
    """Write the rescaled copies (PNG, lossless) under OUT_DIR/<type>/ and OUT_DIR/train_<3d|5d>_rescale.jsonl =
    aio/train_<bench>.jsonl + the copies. Copies are made only from training images that are neither held out
    (aio/heldout_v2.json) nor test-set near-duplicates (sources/leakage_pairs.jsonl): no new image enters training.
    rain: K copies of each RainTrainL pair. haze: K copies per OTS scene, each from one of the scene's 35 hazy
    versions (drawn with the seed). Deterministic: each copy's version and a come from crc32(copy id) ^ RESCALE_SEED."""
    import random
    from multiprocessing import Pool
    held, _ = load_heldout(root)
    flagged = {json.loads(line)["pool"] for line in (root / "sources/leakage_pairs.jsonl").open()}
    canon_out = out_dir.rstrip("/")
    local_out = Path(remap(canon_out))
    local_out.mkdir(parents=True, exist_ok=True)
    base ={b: [json.loads(line) for line in (root / f"aio/train_{b}.jsonl").open()] for b in ("3d", "5d")}
    by_image = {}
    for r in base["5d"]:                                     # 5D's rain / haze rows == 3D's (same training sets)
        if r["type"] in RESCALE_TYPES and r["gt_path"] not in held and r["gt_path"] not in flagged:
            by_image.setdefault((r["type"], r["gt_path"]), []).append(r)
    copies, jobs = [], []
    for (kind, gt), rows in sorted(by_image.items()):
        rows = sorted(rows, key=lambda r: r["id"])
        for k in range(RESCALE_K):
            ident = f"{rows[0]['id'] if kind == 'rain' else 'ots/' + Path(gt).stem}/rs{k}"
            rng = random.Random(zlib.crc32(ident.encode()) ^ RESCALE_SEED)
            src = rows[rng.randrange(len(rows))]
            alpha = round(rng.uniform(RESCALE_LO, RESCALE_HI), 4)
            airlight = _ots_airlight(src["lq_path"]) if kind == "haze" else None
            name = f"{Path(src['lq_path']).stem}_rs{k}_a{alpha:.4f}.png"
            dst_canon = f"{canon_out}/{kind}/{name}"
            jobs.append((src, str(local_out / kind / name), alpha, airlight))
            copies.append({k2: v for k2, v in src.items() if k2 != "monitor"}
                          | {"id": ident, "lq_path": dst_canon,
                             "aug": {"kind": "residual_rescale", "alpha": alpha, "source_id": src["id"],
                                     "airlight": airlight, "k": k}})
    with Pool(workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(_rescale_one, jobs, chunksize=16), 1):
            if n % 1000 == 0 or n == len(jobs):
                print(f"[rescale] {n}/{len(jobs)} images", flush=True)
    summary = {"K": RESCALE_K, "alpha": [RESCALE_LO, RESCALE_HI], "seed": RESCALE_SEED,
               "copies_by_type": dict(Counter(c["type"] for c in copies)),
               "source_images_by_type": dict(Counter(k for k, _ in by_image))}
    for b, rows in base.items():
        ids = {r["id"] for r in rows}
        assert not ids & {c["id"] for c in copies}, "copy ids collide with original ids"
        dst = local_out / f"train_{b}_rescale.jsonl"
        tmp = dst.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows + copies))
        tmp.replace(dst)
        summary[f"train_{b}_rescale"] = {"rows": len(rows) + len(copies), "originals": len(rows)}
    (local_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def stage1_per_benchmark(root, train, out):
    """Real / online half of the per-benchmark Stage 1: only the benchmark's own types and training pairs."""
    flagged = {json.loads(line)["pool"] for line in (root / "sources/leakage_pairs.jsonl").open()}
    flagged |= load_heldout(root)[0]                     # held-out images never enter any stage of the rebuild
    noise = []
    for p in clean_images():
        if str(p) not in flagged:
            r = row("noise", "dfwb_noise", None, p, name=f"{p.parent.name}_{p.stem}")
            r["online_op"] = {"sigma": [1, 50]}               # DCPT's online range, as in the shared Stage 1
            noise.append(r)
    real = {k: [r for r in train[k] if r["gt_path"] not in flagged] for k in ("haze", "rain", "motion", "low")}
    sets = {"3d": real["haze"] + real["rain"] + noise, "5d": real["haze"] + real["rain"] + real["motion"] + real["low"] + noise}
    summary = {}
    for name, rows in sets.items():
        rows = [{k: v for k, v in r.items() if k not in ("repeat", "monitor")} | {"repeat": 1} for r in rows]
        assert len({r["id"] for r in rows}) == len(rows), f"duplicate ids in {name}"
        dst = out / f"stage1_streamA_{name}.jsonl"
        tmp = dst.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.replace(dst)
        summary[f"stage1_streamA_{name}"] = {"rows": len(rows), "by_type": dict(Counter(r["type"] for r in rows)),
                                             "removed_near_duplicates_and_heldout": {k: len(train[k]) - len(v) for k, v in real.items()}}
    (out / "summary_stage1_per_benchmark.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/scratch/p26cs0003/krish/sev10d_v1", help="canonical path (remapped on use)")
    parser.add_argument("--monitor_per_setting", type=int, default=20)
    parser.add_argument("--stage1_per_benchmark", action="store_true",
                        help="write only stage1_streamA_3d / _5d (per-benchmark Stage 1), nothing else")
    parser.add_argument("--heldout", action="store_true",
                        help="write only aio/heldout_v2.json (held-out images of the 3D / 5D rebuild and pilot)")
    parser.add_argument("--split_cache", metavar="CACHE_DIR",
                        help="write CACHE_DIR/manifests/train_dev.jsonl + heldout.jsonl from its train_full.jsonl")
    parser.add_argument("--bench", choices=("3d", "5d"), help="benchmark of --split_cache / --heldout_eval_rows")
    parser.add_argument("--heldout_eval_rows", action="store_true",
                        help="write only aio/heldout_eval_<bench>.jsonl (real held-out pairs, analyzer val_a)")
    parser.add_argument("--rescale", metavar="OUT_DIR",
                        help="write the degradation-residual rescaled rain / haze copies + train_<b>_rescale.jsonl "
                             "under OUT_DIR (canonical path; remapped for writing)")
    parser.add_argument("--workers", type=int, default=16, help="--rescale: image workers")
    args = parser.parse_args()
    root = Path(remap(args.root))
    if args.split_cache:
        return split_cache(root, Path(remap(args.split_cache)), args.bench)
    if args.heldout_eval_rows:
        return heldout_eval_rows(root, args.bench)
    if args.rescale:
        return rescale(root, args.rescale, args.workers)
    train, test = training(), testing()
    bad = {k: (len(v), n) for k, v, n in [(k, train[k], n) for k, n in EXPECTED.items()]
           + [(f"test {k}", test[k], n) for k, n in EXPECTED_TEST.items()] if len(v) != n}
    if bad:
        raise ValueError(f"image counts differ from the published protocol (found, expected): {bad}")
    existing = {}
    for r in [r for g in (*train.values(), *test.values()) for r in g]:       # every referenced file must exist
        for key in ("lq_path", "gt_path"):
            if r[key]:
                p = Path(r[key])
                if p.parent not in existing:
                    existing[p.parent] = {q.name for q in Path(remap(str(p.parent))).iterdir()}
                if p.name not in existing[p.parent]:
                    raise FileNotFoundError(p)

    out = root / "aio"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    if args.heldout:
        flagged = {json.loads(line)["pool"] for line in (root / "sources/leakage_pairs.jsonl").open()}
        data = heldout_split(train, flagged)
        dst = out / "heldout_v2.json"
        if dst.exists() and json.loads(dst.read_text()) != data:
            raise FileExistsError(f"{dst} exists with a different split; the held-out set must never change")
        dst.write_text(json.dumps(data, indent=1) + "\n")
        held = {q for v in data["gt_paths"].values() for q in v}
        dev = {}
        for name, kinds in {"3d": ("noise", "rain", "haze"), "5d": ("noise", "rain", "haze", "motion", "low")}.items():
            rows = [r for k in kinds for r in train[k] if r["gt_path"] not in held]   # Stage 2 of the rebuild
            tmp = out / f"train_{name}_dev.jsonl.tmp"
            tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
            tmp.replace(out / f"train_{name}_dev.jsonl")
            dev[f"train_{name}_dev"] = dict(Counter(r["type"] for r in rows))
        return print(json.dumps(data["counts"] | {"gopro_sequences": data["gopro_sequences"]} | dev, indent=2))
    if args.stage1_per_benchmark:
        return stage1_per_benchmark(root, train, out)

    def write(name, rows):
        assert len({r["id"] for r in rows}) == len(rows), f"duplicate ids in {name}"
        tmp = out / f"{name}.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.replace(out / f"{name}.jsonl")
        summary[name] = {"rows": len(rows), "samples_per_epoch": sum(r["repeat"] for r in rows),
                         "samples_by_setting": dict(Counter({s: sum(r["repeat"] for r in rows if r["setting"] == s)
                                                             for s in dict.fromkeys(r["setting"] for r in rows)}))}

    tasks = {"3d": ("noise", "rain", "haze"), "5d": ("noise", "rain", "haze", "motion", "low")}
    tests = {"3d": ("haze", "rain", "noise15", "noise25", "noise50"), "5d": ("haze", "rain", "noise25", "motion", "low")}
    monitored = {k: flag_monitor(v, args.monitor_per_setting) for k, v in train.items()}
    for name in tasks:
        write(f"train_{name}", [r for k in tasks[name] for r in train[k]])
        write(f"monitor_{name}", [r for k in tasks[name] for r in monitored[k]])
        write(f"test_{name}", [r for k in tests[name] for r in test[k]])

    # Restricted Stage 1, real / online half: DCPT's online degradations (their ranges), on the benchmarks' clean images
    flagged = {json.loads(line)["pool"] for line in (root / "sources/leakage_pairs.jsonl").open()}
    online = {"noise": {"sigma": [1, 50]}, "jpeg": {"quality_choice": [10, 20, 30, 40, 50]}, "mosaic": {},
              "inpaint": {"lines": [5, 10], "thickness": [5, 10]}}
    stage1 = [r for k in ("haze", "rain") for r in train[k] if r["gt_path"] not in flagged]
    for kind, op in online.items():
        for p in clean_images():
            if str(p) not in flagged:
                r = row(kind, f"dfwb_{kind}", None, p, name=f"{p.parent.name}_{p.stem}")
                r["online_op"] = op
                stage1.append(r)
    stage1 = [{k: v for k, v in r.items() if k not in ("repeat", "monitor")} | {"repeat": 1} for r in stage1]
    write("stage1_streamA", stage1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
