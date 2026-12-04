"""Haze distribution diagnostic: does Sev10D haze match the haze of the target benchmarks?

Reference-free statistics follow the CV dehazing study (Team Sharanga, 2026): mean dark channel
(haze-density proxy) and blue-minus-red cast of the estimated airlight. Because every set here is
paired, we also measure the haze relative to its own clean image, which removes scene-content effects:
  d_dcp       dark-channel lift, mean(DC(hazy)) - mean(DC(clear))
  t_proxy     RMS-contrast ratio std(gray hazy) / std(gray clear)  (= t for homogeneous haze)
  veil_cast   (dB - dR) / mean(d) of the added veil, d = mean(hazy) - mean(clear) per channel
  psnr_in     input PSNR
All images are resized to long side 512 (INTER_AREA) first, so the 15x15 dark-channel patch means the
same thing on every set.

Sets: Sev10D train renders (haze-only per severity bin, plus the CDD-11 haze mixes), CDD-11 TRAIN
(never test), OTS (RESIDE train) and SOTS-outdoor (a test set: measured for diagnosis only, never
used for calibration).
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sev10d.pack import PackReader  # noqa: E402

ROOT = Path("/scratch/p26cs0003/krish")
MANIFEST = ROOT / "sev10d_v1/data/manifests/train.jsonl"
CDD_TRAIN = ROOT / "datasets/CDD11/train/CDD-11_train"
OTS = ROOT / "datasets/standard/OTS"
SOTS = ROOT / "datasets/standard/test/SOTS_outdoor"
OUT = ROOT / "sev10d_v1/diagnostics/haze_stats"
CDD_MIXES = ("haze", "low_haze", "haze_rain", "haze_snow", "low_haze_rain", "low_haze_snow")
PCTS = (5, 25, 50, 75, 95)
_reader = None


def resize512(img):
    h, w = img.shape[:2]
    s = 512.0 / max(h, w)
    return img if s >= 1 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def dark_channel(img, patch=15):
    return cv2.erode(img.min(axis=2), np.ones((patch, patch), np.uint8))


def stats(hazy, clear):
    hazy, clear = resize512(hazy), resize512(clear)
    if clear.shape != hazy.shape:
        clear = cv2.resize(clear, (hazy.shape[1], hazy.shape[0]), interpolation=cv2.INTER_AREA)
    dc = dark_channel(hazy)
    top = dc >= np.quantile(dc, 0.999)                      # He et al. airlight estimate
    a = hazy[top].mean(axis=0)
    gh, gc = hazy.mean(axis=2), clear.mean(axis=2)
    d = hazy.reshape(-1, 3).mean(0) - clear.reshape(-1, 3).mean(0)
    mse = float(np.mean((hazy - clear) ** 2))
    return {
        "dcp": float(dc.mean()),
        "cast": float(a[2] - a[0]),
        "A_lum": float(a.mean()),
        "sat": float(cv2.cvtColor(hazy, cv2.COLOR_RGB2HSV)[..., 1].mean()),
        "d_dcp": float(dc.mean() - dark_channel(clear).mean()),
        "t_proxy": float(gh.std() / max(gc.std(), 1e-4)),
        "veil_cast": float((d[2] - d[0]) / d.mean()) if d.mean() > 0.02 else float("nan"),
        "psnr_in": 99.0 if mse < 1e-12 else float(10 * np.log10(1.0 / mse)),
    }


def load(ref):
    global _reader
    if _reader is None:
        _reader = PackReader()
    return _reader.read(ref)


def job(item):
    group, meta, hazy_ref, clear_ref = item
    try:
        return group, meta, stats(load(hazy_ref), load(clear_ref))
    except Exception as exc:  # noqa: BLE001 - report and keep going
        return group, meta, {"error": f"{type(exc).__name__}: {exc}"}


def items(args, rng):
    out = []
    by_mix = {m: [] for m in CDD_MIXES}
    for line in open(MANIFEST):
        r = json.loads(line)
        if r["composition"] in by_mix:
            by_mix[r["composition"]].append(r)
    for mix, rows in by_mix.items():
        for r in rows:
            p = r["rendering_parameters"].get("haze", {})
            meta = {"bin": r["severity_bins"][1], "dataset": r["dataset"], "beta": p.get("beta"), "A": p.get("A")}
            out.append((f"ours:{mix}", meta, [r["image_pack"], r["image_offset"], r["image_nbytes"]],
                        r["source_image"]))
    for mix in CDD_MIXES:
        for p in sorted((CDD_TRAIN / mix).glob("*.png")):
            out.append((f"cdd_train:{mix}", {}, str(p), str(CDD_TRAIN / "clear" / p.name)))
    ots = sorted((OTS / "hazy").glob("*.jpg"))
    for i in rng.choice(len(ots), size=min(args.ots_n, len(ots)), replace=False):
        p = ots[i]
        sid, a, beta = p.stem.split("_")
        out.append(("ots", {"A": float(a), "beta": float(beta)}, str(p), str(OTS / "clear" / f"{sid}.jpg")))
    for p in sorted((SOTS / "hazy").glob("*")):
        sid, a, beta = p.stem.split("_")
        gt = next((SOTS / "gt").glob(f"{sid}.*"))
        out.append(("sots_test", {"A": float(a), "beta": float(beta)}, str(p), str(gt)))
    return out


def summarise(values):
    v = np.asarray([x for x in values if np.isfinite(x)], np.float64)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), **{f"p{q}": float(np.percentile(v, q)) for q in PCTS}}


def w1(a, b):
    """1-D Wasserstein distance between two samples (quantile form)."""
    a = np.sort([x for x in a if np.isfinite(x)])
    b = np.sort([x for x in b if np.isfinite(x)])
    q = np.linspace(0, 1, 201)
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--ots-n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = items(args, np.random.default_rng(args.seed))
    print(f"{len(todo)} images", flush=True)
    rows, errors = [], []
    with Pool(args.workers) as pool:
        for i, (group, meta, s) in enumerate(pool.imap_unordered(job, todo, chunksize=8)):
            (errors if "error" in s else rows).append({"group": group, **meta, **s})
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
    with open(OUT / "per_image.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    keys = ("dcp", "cast", "A_lum", "sat", "d_dcp", "t_proxy", "veil_cast", "psnr_in")
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
        if r["group"] == "ours:haze":
            groups.setdefault(f"ours:haze:bin{r['bin']}", []).append(r)
            web = r["dataset"] in ("snow100k", "rain13k", "ots")
            groups.setdefault("ours:haze:web" if web else "ours:haze:hq", []).append(r)
    summary = {g: {k: summarise([r[k] for r in rs]) for k in keys} for g, rs in sorted(groups.items())}

    # distance of each of our groups to its CDD-11 train counterpart
    dist = {}
    for mix in CDD_MIXES:
        a, b = groups.get(f"ours:{mix}", []), groups.get(f"cdd_train:{mix}", [])
        if a and b:
            dist[mix] = {k: w1([r[k] for r in a], [r[k] for r in b]) for k in keys}
    # where CDD-11 / OTS / SOTS haze-only images would fall among our haze bins (nearest bin median, d_dcp)
    med = {b: summary[f"ours:haze:bin{b}"]["d_dcp"]["p50"] for b in (1, 2, 3)}
    edges = [(med[1] + med[2]) / 2, (med[2] + med[3]) / 2]
    placement = {}
    for g in ("cdd_train:haze", "ots", "sots_test"):
        v = np.asarray([r["d_dcp"] for r in groups.get(g, [])])
        if v.size:
            placement[g] = {"below_bin1_median": float(np.mean(v < med[1])),
                            "bin1": float(np.mean(v < edges[0])),
                            "bin2": float(np.mean((v >= edges[0]) & (v < edges[1]))),
                            "bin3": float(np.mean(v >= edges[1])),
                            "above_bin3_median": float(np.mean(v > med[3]))}
    report = {"summary": summary, "w1_ours_vs_cdd_train": dist, "nearest_bin_by_d_dcp": placement,
              "bin_medians_d_dcp": med, "errors": errors[:50], "n_errors": len(errors), "args": vars(args)}
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {OUT}/report.json ({len(rows)} rows, {len(errors)} errors)")


if __name__ == "__main__":
    main()
