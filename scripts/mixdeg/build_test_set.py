#!/usr/bin/env python3
"""Mixed-degradation TEST sets: DIV2K-valid and Urban100 x 13 fixed settings, rendered with the Sev10D renderer.

Same renderer, bins and asset conventions as the training corpus (scripts/sev10d/prepare_assets.py,
sev10d/ops.render, render order low -> rain -> snow -> haze -> blur -> noise):
  clean  working copy, long side min(native, 720), INTER_AREA          -> <out>/<bench>/gt/<name>.png (the GT)
  light  max-RGB + Gaussian sigma 3, uint8                              (low light)
  depth  MiDaS DPT_Large, min-max inverse depth, uint8, fp16 autocast   (haze; GPU)
  snow   the Sev10D snow-mask bank (<v1>/assets/snow_masks.jsonl, S/M/L = bins 1/2/3)
Settings (mixdeg/settings.py): low, haze, rain, snow, noise, blur, H-R, H-N, H-N-R, LL-H-N-R, LL-H-N-S, LL-H-N-B-R,
LL-H-N-B-S; every setting on every image (all 13 also on indoor images).
Severity levels (bins 1-3), balanced per bench and setting over its images (seeded, see balanced_levels):
  1 type      levels split as evenly as possible (34 / 33 / 33 for 100 images)
  2-3 types   all 3^k joint level combinations cycled equally (each type is then balanced too)
  4-5 types   each type's levels balanced; at most 2 types severe per image (the training corpus' cap)
  then the level patterns are shuffled over the images. Parameters inside a bin come from the row's render_seed.
Outputs <out>/<bench>/<setting>/<name>.png and <out>/manifests/test_<bench>.jsonl:
  {id, bench, setting, lq_path, gt_path, image, active_degradations, severity_bins (10, TYPES order), levels,
   render_seed, rendering_parameters, input_psnr}
Resumable: existing images are kept (the row is recomputed identically). Run:
  python scripts/mixdeg/build_test_set.py --out $R/test --v1 $V1 --div2k_valid <dir with 0801-0900.png> \
      --urban100 <dir with img_001-100.png>
"""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mixdeg.settings import TEST_SETTINGS, setting_types  # noqa: E402
from sev10d import ops  # noqa: E402
from sev10d.assets import SnowMaskBank  # noqa: E402
from sev10d.pack import remap  # noqa: E402
from sev10d.types import RENDER_ORDER, SEVERE_CAP_K, SEVERE_CAP_MAX, TYPES  # noqa: E402

MAX_SIDE = 720
SEED = "mixdeg_test_v1"


def seed_of(*parts):
    return int(hashlib.sha256("|".join(map(str, (SEED,) + parts)).encode()).hexdigest()[:15], 16)


# ---------------------------------------------------------------------------------------------------- levels
def balanced_levels(types, n, rng):
    """n level dicts {type: 1..3} for one setting, balanced as described in the module docstring."""
    k = len(types)
    if k <= 3:
        states = list(itertools.product((1, 2, 3), repeat=k))
        full, rest = divmod(n, len(states))
        patterns = states * full                          # every joint combination equally often
        counts = np.zeros((k, 4), np.int64)
        for p in patterns:
            for j, v in enumerate(p):
                counts[j, v] += 1
        pool = [states[i] for i in rng.permutation(len(states))]
        for _ in range(rest):                             # leftover: greedily keep each type's levels balanced
            best = min(pool, key=lambda p: sum(counts[j, v] for j, v in enumerate(p)))
            pool.remove(best)
            patterns.append(best)
            for j, v in enumerate(best):
                counts[j, v] += 1
    else:
        cols = []
        for j in range(k):
            col = [1 + (i + j) % 3 for i in range(n)]          # rotate remainders between types
            cols.append([col[i] for i in rng.permutation(n)])
        patterns = [list(p) for p in zip(*cols)]
        if k >= SEVERE_CAP_K:
            for _ in range(100 * n):                            # swap severe levels within a type until capped
                over = [i for i, p in enumerate(patterns) if sum(v == 3 for v in p) > SEVERE_CAP_MAX]
                if not over:
                    break
                i = over[0]
                j = int(rng.choice([t for t in range(k) if patterns[i][t] == 3]))
                cands = [q for q, p in enumerate(patterns)
                         if p[j] != 3 and sum(v == 3 for v in p) < SEVERE_CAP_MAX]
                q = int(rng.choice(cands))
                patterns[i][j], patterns[q][j] = patterns[q][j], patterns[i][j]
            else:
                raise RuntimeError("severe cap not reachable")
        patterns = [tuple(p) for p in patterns]
    order = rng.permutation(n)
    return [dict(zip(types, patterns[i])) for i in order]


# ---------------------------------------------------------------------------------------------------- assets
def working_copy(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    light = cv2.GaussianBlur(img.max(axis=2).astype(np.float32) / 255.0, (0, 0), 3.0)
    light = np.clip(np.clip(light, 1e-3, 1.0) * 255.0, 0, 255).astype(np.uint8)
    return img, light                                           # BGR uint8, gray uint8 (prepare_assets.py)


class Depth:
    def __init__(self):
        import torch
        self.torch = torch
        self.model = torch.hub.load("intel-isl/MiDaS", "DPT_Large").cuda().eval()
        self.transform = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform

    def __call__(self, rgb_u8):
        torch = self.torch
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            pred = self.model(self.transform(rgb_u8).cuda())
        pred = torch.nn.functional.interpolate(pred.unsqueeze(1).float(), size=rgb_u8.shape[:2], mode="bicubic",
                                               align_corners=False).squeeze().cpu().numpy()
        d = (pred - pred.min()) / max(float(pred.max() - pred.min()), 1e-6)
        return np.clip(d * 255.0, 0, 255).astype(np.uint8)    # prepare_assets.py: near = bright


def list_bench(args):
    benches = {}
    if args.div2k_valid:
        files = [Path(args.div2k_valid) / f"{k:04d}.png" for k in range(801, 901)]
        benches["div2k"] = [p for p in files if p.exists()]
    if args.urban100:
        benches["urban100"] = sorted(Path(args.urban100).glob("img_*.png"))
    for b, files in benches.items():
        expected = 100
        if len(files) != expected and not args.limit:
            raise SystemExit(f"{b}: found {len(files)} images, expected {expected}")
        if args.limit:
            benches[b] = files[:args.limit]
    return benches


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="test folder, e.g. $R/test")
    ap.add_argument("--v1", required=True, help="Sev10D v1 root (calibration/ and assets/snow_masks.jsonl)")
    ap.add_argument("--div2k_valid", default=None)
    ap.add_argument("--urban100", default=None)
    ap.add_argument("--bins", default=None, help="default <v1>/calibration/severity_bins_v1_calibrated.yml")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N images per bench")
    args = ap.parse_args()
    v1 = Path(remap(args.v1))
    cfg = yaml.safe_load(open(args.bins or v1 / "calibration/severity_bins_v1_calibrated.yml"))
    bank = SnowMaskBank(v1 / "assets")
    out = Path(args.out)
    depth = None
    summary = {"bins_version": cfg.get("version"), "settings": list(TEST_SETTINGS), "benches": {}}
    for bench, files in list_bench(args).items():
        names = [p.stem for p in files]
        levels = {s: balanced_levels(setting_types(s), len(files), np.random.default_rng(seed_of("levels", bench, s)))
                  for s in TEST_SETTINGS}
        rows = []
        for n, path in enumerate(files):
            name = names[n]
            gt_path = out / bench / "gt" / f"{name}.png"
            bgr, light_u8 = working_copy(path)
            if not gt_path.exists():
                gt_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(gt_path), bgr)
            clean = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            depth_path = out / bench / "depth" / f"{name}.png"           # kept: provenance + resumability
            if not depth_path.exists():
                depth = depth or Depth()
                depth_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(depth_path), depth((clean * 255).round().astype(np.uint8)))
            d_u8 = cv2.imread(str(depth_path), cv2.IMREAD_GRAYSCALE)
            assets = {"light": light_u8.astype(np.float32) / 255.0, "depth": d_u8.astype(np.float32) / 255.0,
                      "snow_mask": bank}
            for setting in TEST_SETTINGS:
                lv = levels[setting][n]
                active = [t for t in RENDER_ORDER if t in lv]
                seed = seed_of("render", bench, setting, name)
                lq_path = out / bench / setting / f"{name}.png"
                image, params = ops.render(clean, active, lv, np.random.default_rng(seed), cfg, assets)
                u8 = ops.to_uint8(image)
                if not lq_path.exists():
                    lq_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(lq_path), cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))
                rows.append({"id": f"{bench}_{setting}_{name}", "bench": bench, "setting": setting,
                             "lq_path": str(lq_path), "gt_path": str(gt_path), "image": name,
                             "active_degradations": active, "levels": lv,
                             "severity_bins": [lv.get(t, 0) for t in TYPES], "render_seed": seed,
                             "rendering_parameters": params,
                             "input_psnr": round(ops.psnr(clean, u8.astype(np.float32) / 255.0), 4)})
            if n % 10 == 0:
                print(json.dumps({"bench": bench, "done": n + 1, "of": len(files)}), flush=True)
        man = out / "manifests" / f"test_{bench}.jsonl"
        man.parent.mkdir(parents=True, exist_ok=True)
        man.write_text("".join(json.dumps(r, sort_keys=True, default=float) + "\n" for r in rows))
        per = {s: {str(b): sum(r["levels"].get(t) == b for r in rows if r["setting"] == s for t in r["levels"])
                   for b in (1, 2, 3)} for s in TEST_SETTINGS}
        summary["benches"][bench] = {"images": len(files), "rows": len(rows),
                                     "manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest(),
                                     "level_counts": per,
                                     "max_severe_per_image": max(sum(v == 3 for v in r["levels"].values()) for r in rows)}
    (out / "test_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({b: {k: v for k, v in s.items() if k != "level_counts"} for b, s in summary["benches"].items()},
                     indent=1))


if __name__ == "__main__":
    main()
