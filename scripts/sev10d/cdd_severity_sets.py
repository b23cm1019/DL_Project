#!/usr/bin/env python3
"""CDD-11-domain severity test sets for the Arm F ablations (2026-12-28), rendered with CDD-11's OWN operators.

The operators are OneRestore's syn_data.py (the code that made CDD-11), as re-implemented in
scripts/generate_severity_cdd11_synthetic.py: illumination-guided low light (gamma + Gaussian noise), additive rain
mask, snow-mask blending, depth-based haze t = exp(-min(1 - blur(depth), 0.7) * beta), order low -> rain -> snow -> haze.
CDD-11's own strength ranges (syn_data.py defaults): low gamma U[2, 3], noise std U[0.03, 0.08]; haze beta U[1, 2],
airlight U[0.6, 0.9]; rain and snow masks at full strength 1.0. Clean scenes = the 200 CDD-11 TEST scenes, so every
GT is a CDD-11 test GT and no scene was seen in training. Depth / illumination maps come from
scripts/prepare_severity_synthetic_assets.py (MiDaS DPT_Large depth, max-RGB illumination: logged substitutes for
OneRestore's MegaDepth / LIME maps); rain / snow masks are the OneRestore syn_data masks.

Sets (each a jsonl manifest for scripts/evaluate_cdd11_full.py --manifest; rows {id, setting, lq_path, gt_path, ...}):
  r0      renderer check: low / haze / rain / snow at CDD-11's own random strengths, 50 scenes each (200).
          Arm F on r0 vs on the same 50 scenes of CDD-11's own single-type settings = the renderer gap.
  sweep   severity sweep: each type at 5 fixed levels on 50 scenes (1,000). One factor per type (airlight fixed
          0.75); the same noise / mask draw for every level of a scene, so only the level changes.
  twosev  two-severity composites: one type at a LIGHT and a HEAVY level in one image,
          LQ = m * heavy + (1 - m) * light with the cdd_composites soft mask (30-70 % area, feathered), GT clean;
          100 scenes x 4 types (400). Evaluate with --regions: psnr_a = heavy region, psnr_b = light region.
  combos  unseen combinations (never in CDD-11): rain+snow, low+rain+snow, haze+rain+snow, low+haze+rain+snow at
          CDD-11's random strengths, 50 scenes each (200).

  python scripts/sev10d/cdd_severity_sets.py build [--sets r0 sweep twosev combos]   (CPU, ~10 min)
  python scripts/sev10d/cdd_severity_sets.py check --tag cutmix|old ...               analyzer-only metrics (GPU)
"""
import argparse
import importlib.util
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sev10d.pack import remap  # noqa: E402
from cdd_composites import soft_mask  # noqa: E402


def _load_ops():
    spec = importlib.util.spec_from_file_location("cdd11_ops", ROOT / "scripts" / "generate_severity_cdd11_synthetic.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.syn_low, mod.syn_haze


syn_low, syn_haze = _load_ops()

TEST = "/scratch/p26cs0003/krish/datasets/CDD11/test"
ASSETS = "/scratch/p26cs0003/krish/datasets/CDD11/test_assets"
OUT = "/scratch/p26cs0003/krish/datasets/CDD11/test_severity"
CUTMIX_S2 = "/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap_CutMix/models"
OLD_S2 = "/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models"
FOUR = ("low", "haze", "rain", "snow")
AIRLIGHT_SWEEP = 0.75
# 5 levels per type. low / haze: L2-L4 span CDD-11's range (min, mid, max), L1 lighter, L5 heavier.
# rain / snow: CDD-11 always uses the full mask (1.0) = L3; L1-L2 lighter, L4-L5 heavier.
LEVELS = {
    "low": [{"gamma": 1.5, "noise_std": 0.02}, {"gamma": 2.0, "noise_std": 0.03}, {"gamma": 2.5, "noise_std": 0.055},
            {"gamma": 3.0, "noise_std": 0.08}, {"gamma": 3.5, "noise_std": 0.10}],
    "haze": [{"beta": b, "atmospheric_light": AIRLIGHT_SWEEP} for b in (0.5, 1.0, 1.5, 2.0, 2.5)],
    "rain": [{"intensity": s} for s in (0.5, 0.75, 1.0, 1.25, 1.5)],
    "snow": [{"intensity": s} for s in (0.5, 0.75, 1.0, 1.25, 1.5)],
}
IN_RANGE = {"low": (2, 3, 4), "haze": (2, 3, 4), "rain": (3,), "snow": (3,)}
# two-severity pairs (light level, heavy level), all within or below CDD-11's heaviest strength
TWOSEV = {"low": (2, 4), "haze": (2, 4), "rain": (1, 3), "snow": (1, 3)}
COMBOS = (("rain", "snow"), ("low", "rain", "snow"), ("haze", "rain", "snow"), ("low", "haze", "rain", "snow"))


def seed_of(*parts):
    return int.from_bytes("/".join(map(str, parts)).encode(), "little") % (2 ** 63)


def cdd11_params(rng):
    """CDD-11's own random strengths (OneRestore syn_data.py defaults)."""
    return {"low": {"gamma": float(rng.uniform(2, 3)), "noise_std": float(rng.uniform(0.03, 0.08))},
            "haze": {"beta": float(rng.uniform(1, 2)), "atmospheric_light": float(rng.uniform(0.6, 0.9))},
            "rain": {"intensity": 1.0}, "snow": {"intensity": 1.0}}


def render(clean, assets, active, params, noise_seed):
    """CDD-11 composition order low -> rain -> snow -> haze; clean / maps float32 RGB [0, 1]."""
    out = clean.copy()
    if "low" in active:
        out = syn_low(out, assets["light"], params["low"]["gamma"], params["low"]["noise_std"],
                      np.random.default_rng(noise_seed))
    if "rain" in active:
        out = np.clip(out + params["rain"]["intensity"] * assets["rain"], 0, 1)
    if "snow" in active:
        m = np.clip(params["snow"]["intensity"] * assets["snow"], 0, 1)
        out = np.clip(out * (1 - m) + m, 0, 1)
    if "haze" in active:
        out = syn_haze(out, assets["depth"], params["haze"]["beta"], params["haze"]["atmospheric_light"])
    return out


def to_u8(x):
    return np.clip(np.round(x * 255), 0, 255).astype(np.uint8)


def read_rgb(path, gray=False):
    img = cv2.imread(remap(str(path)), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return (img if gray else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).astype(np.float32) / 255.0


class Scenes:
    def __init__(self, test_root, asset_root):
        self.test = Path(test_root)
        rows = [json.loads(line) for line in open(remap(str(Path(asset_root) / "source_assets.jsonl")))]
        self.maps = {Path(r["source_relpath"]).name: r for r in rows}
        self.rain = sorted(p for p in Path(remap(str(Path(asset_root) / "rain_mask"))).iterdir() if p.is_file())
        self.snow = sorted(p for p in Path(remap(str(Path(asset_root) / "snow_mask"))).iterdir() if p.is_file())
        self.names = sorted(p.name for p in Path(remap(str(self.test / "clear"))).glob("*.png"))
        missing = [n for n in self.names if n not in self.maps]
        if missing or not self.rain or not self.snow:
            raise FileNotFoundError(f"assets missing for {len(missing)} scenes / masks: run prepare_severity_synthetic_assets.py")

    def load(self, name, rng):
        clean = read_rgb(self.test / "clear" / name)
        h, w = clean.shape[:2]
        r = self.maps[name]
        rain = cv2.resize(read_rgb(self.rain[int(rng.integers(len(self.rain)))]), (w, h))
        snow = cv2.resize(read_rgb(self.snow[int(rng.integers(len(self.snow)))]), (w, h))
        return clean, {"light": cv2.resize(read_rgb(r["light_path"], gray=True), (w, h)),
                       "depth": cv2.resize(read_rgb(r["depth_path"], gray=True), (w, h)), "rain": rain, "snow": snow}


def write(out, rel, img):
    path = Path(remap(str(out / rel)))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img):
        raise RuntimeError(f"could not write {path}")
    return str(out / rel)


def build(args):
    sc, out, gt = Scenes(args.test_root, args.assets), Path(args.out), Path(args.test_root) / "clear"
    every4, every2 = sc.names[::4][:50], sc.names[::2][:100]
    start = time.time()
    for name in args.sets:
        rows = []
        if name == "r0":
            for t in FOUR:
                for s in every4:
                    rng = np.random.default_rng(seed_of("r0", t, s))
                    clean, assets = sc.load(s, rng)
                    p = cdd11_params(rng)
                    lq = write(out, f"r0/{t}/{s}", to_u8(render(clean, assets, (t,), p, seed_of("r0n", t, s))))
                    rows.append({"id": f"r0/{t}/{s}", "setting": f"r0_{t}", "lq_path": lq, "gt_path": str(gt / s),
                                 "type": t, "params": p[t]})
        elif name == "sweep":
            for t in FOUR:
                for s in every4:
                    rng = np.random.default_rng(seed_of("sweep", t, s))
                    clean, assets = sc.load(s, rng)
                    for lv, p in enumerate(LEVELS[t], 1):
                        lq = write(out, f"sweep/{t}_L{lv}/{s}",
                                   to_u8(render(clean, assets, (t,), {t: p}, seed_of("sweepn", t, s))))
                        rows.append({"id": f"sweep/{t}_L{lv}/{s}", "setting": f"{t}_L{lv}", "lq_path": lq,
                                     "gt_path": str(gt / s), "type": t, "level": lv, "params": p,
                                     "in_cdd11_range": lv in IN_RANGE[t]})
        elif name == "twosev":
            for t in FOUR:
                lo, hi = TWOSEV[t]
                for s in every2:
                    rng = np.random.default_rng(seed_of("twosev", t, s))
                    clean, assets = sc.load(s, rng)
                    light = render(clean, assets, (t,), {t: LEVELS[t][lo - 1]}, seed_of("twosevn", t, s))
                    heavy = render(clean, assets, (t,), {t: LEVELS[t][hi - 1]}, seed_of("twosevn", t, s))
                    m = soft_mask(clean.shape[0], clean.shape[1], rng)
                    lq = write(out, f"twosev/{t}/{s}", to_u8(m[..., None] * heavy + (1 - m[..., None]) * light))
                    mp = write(out, f"twosev/{t}/mask/{s}", np.round(m * 255).astype(np.uint8))
                    rows.append({"id": f"twosev/{t}/{s}", "setting": f"{t}_2sev", "lq_path": lq, "gt_path": str(gt / s),
                                 "mask_path": mp, "type": t, "level_a": hi, "level_b": lo,
                                 "area_a": round(float(m.mean()), 4), "note": "region a (mask 1) = heavy"})
        elif name == "combos":
            for combo in COMBOS:
                tag = "_".join(combo)
                for s in every4:
                    rng = np.random.default_rng(seed_of("combos", tag, s))
                    clean, assets = sc.load(s, rng)
                    p = cdd11_params(rng)
                    lq = write(out, f"combos/{tag}/{s}", to_u8(render(clean, assets, combo, p, seed_of("combosn", tag, s))))
                    rows.append({"id": f"combos/{tag}/{s}", "setting": tag, "lq_path": lq, "gt_path": str(gt / s),
                                 "types": list(combo), "params": {k: p[k] for k in combo}})
        else:
            raise ValueError(name)
        manifest = Path(remap(str(out / f"{name}.jsonl")))
        manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(json.dumps({"set": name, "images": len(rows), "manifest": str(manifest), "s": round(time.time() - start)}),
              flush=True)


def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).correlation) if len(set(x)) > 1 and len(set(y)) > 1 else None


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    s = np.concatenate([pos, neg])
    ranks = np.empty(len(s))
    ranks[s.argsort(kind="stable")] = np.arange(1, len(s) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def check(args):
    """Analyzer-only metrics (no restorer). Expected severity E = sum_k k * p_k over the ordinal bins (0 = absent).
    sweep : Spearman rho(level, E) per type, image head and map mean; mean E per level.
    twosev: per-cell E on heavy cells (mask cover > 0.8) vs light cells (< 0.2): AUC and means; the image head gives
            one value per image, so its AUC is 0.5 by construction (what a global vector can encode).
    r0 / combos: presence (1 - p_absent > 0.5) accuracy per type vs the rendered types."""
    import torch
    import torch.nn.functional as F
    from basicsr.utils.severity_full_analysis import read_rgb_tensor
    from cache_conditions import AnalysisCopy
    from sev10d.types import INDEX

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnalysisCopy(str(ROOT / args.config), args.generator, args.extractor).to(device).eval()
    result, start = {"tag": args.tag, "config": args.config, "generator": args.generator}, time.time()
    for name in args.sets:
        rows = [json.loads(line) for line in open(remap(str(Path(args.out) / f"{name}.jsonl")))]
        acc = defaultdict(lambda: defaultdict(list))
        for n, r in enumerate(rows):
            with torch.inference_mode():
                maps, logits = model(read_rgb_tensor(remap(r["lq_path"]))[None].to(device))
            p_map, p_img = maps.float().softmax(1).cpu(), logits.float().softmax(-1).cpu()
            k = torch.arange(p_img.shape[-1], dtype=torch.float32)
            if name == "sweep":
                i = INDEX[r["type"]]
                a = acc[r["type"]]
                a["level"].append(r["level"])
                a["e_img"].append(float((p_img[i] * k).sum()))
                a["e_map"].append(float((p_map[i] * k[:, None, None]).sum(0).mean()))
            elif name == "twosev":
                i = INDEX[r["type"]]
                m = torch.from_numpy(read_rgb(r["mask_path"], gray=True))
                h, w = p_map.shape[-2:]
                m = F.pad(m[None, None], (0, w * 8 - m.shape[1], 0, h * 8 - m.shape[0]), mode="replicate")
                cover = F.avg_pool2d(m, 8)[0, 0]
                e = (p_map[i] * k[:, None, None]).sum(0)
                pos, neg = e[cover > 0.8].numpy(), e[cover < 0.2].numpy()
                if len(pos) >= 16 and len(neg) >= 16:
                    a = acc[r["type"]]
                    a["auc_map"].append(auc(pos, neg))
                    a["e_heavy"].append(float(pos.mean()))
                    a["e_light"].append(float(neg.mean()))
                    a["e_img"].append(float((p_img[i] * k).sum()))
            else:
                truth = set(r.get("types") or [r["type"]])
                for t in FOUR:
                    pres = float(1 - p_img[INDEX[t], 0]) > 0.5
                    acc[r["setting"]][f"acc_{t}"].append(float(pres == (t in truth)))
                acc[r["setting"]]["all_correct"].append(float(all(
                    (float(1 - p_img[INDEX[t], 0]) > 0.5) == (t in truth) for t in FOUR)))
            if n % 200 == 0:
                print(json.dumps({"check": name, "n": n, "of": len(rows), "s": round(time.time() - start)}), flush=True)
        summary = {}
        for g, a in acc.items():
            if name == "sweep":
                lv = a["level"]
                summary[g] = {"rho_img": spearman(lv, a["e_img"]), "rho_map": spearman(lv, a["e_map"]),
                              "e_img_by_level": [float(np.mean([e for l, e in zip(lv, a["e_img"]) if l == j])) for j in range(1, 6)],
                              "e_map_by_level": [float(np.mean([e for l, e in zip(lv, a["e_map"]) if l == j])) for j in range(1, 6)],
                              "n": len(lv)}
            else:
                summary[g] = {f: float(np.mean([x for x in v if x is not None])) for f, v in a.items()} | \
                             {"n": len(next(iter(a.values())))}
        result[name] = summary
        print(json.dumps({name: summary}, indent=1), flush=True)
    out = Path(remap(args.analysis_out))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"severity_sets_analyzer_{args.tag}.json").write_text(json.dumps(result, indent=1))
    print(f"saved {out / f'severity_sets_analyzer_{args.tag}.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "check"])
    ap.add_argument("--sets", nargs="+", default=["r0", "sweep", "twosev", "combos"],
                    choices=["r0", "sweep", "twosev", "combos"])
    ap.add_argument("--test_root", default=TEST)
    ap.add_argument("--assets", default=ASSETS)
    ap.add_argument("--out", default=OUT, help="output root (SEV10D_REMAP applied)")
    ap.add_argument("--tag", default="cutmix", help="check: name of the analyzer in the output file")
    ap.add_argument("--config", default="options/sev10d/stage2_cdd_restormer_enctap_cutmix.yml")
    ap.add_argument("--generator", default=f"{CUTMIX_S2}/net_g_latest.pth")
    ap.add_argument("--extractor", default=f"{CUTMIX_S2}/net_extractor_latest.pth")
    ap.add_argument("--analysis_out", default="/scratch/p26cs0003/krish/analysis/severity_sets")
    args = ap.parse_args()
    build(args) if args.command == "build" else check(args)


if __name__ == "__main__":
    main()
