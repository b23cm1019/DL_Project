#!/usr/bin/env python3
"""Same-scene CDD-11 test composites: a spatially varying degradation with an UNCHANGED ground truth.

All 11 CDD-11 test settings share the same 200 scenes, so for a pair of settings (A, B) and one scene,
    LQ = m * LQ_A + (1 - m) * LQ_B,   GT = the scene's clean image (untouched)
with m a seeded soft mask (smooth random regions, 30-70 % area, feathered 4-16 px). The degradation boundary
is not a content edge, so only a model that reads WHERE the degradation is can restore both regions.

  build  write the composites + masks + manifest.jsonl (rows {id, setting = "A|B", lq_path, gt_path, ...}),
         evaluated with scripts/evaluate_cdd11_full.py --manifest <out>/manifest.jsonl
  check  analyzer localization before any training: for the type(s) that differ between A and B, presence on the
         cells covered (> 80 %) by the side that HAS the type vs the side that does not; map accuracy and AUC vs
         the image-level head broadcast to every cell (what the global FiLM gets)

  python scripts/sev10d/cdd_composites.py build                  # 10 pairs x 100 scenes (~5 min, CPU)
  python scripts/sev10d/cdd_composites.py check                  # EncTap analyzer (~5 min on a GPU)
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from basicsr.utils.severity_full_analysis import read_rgb_tensor  # noqa: E402
from sev10d.pack import remap  # noqa: E402
from sev10d.types import TYPES  # noqa: E402

TEST = "/scratch/p26cs0003/krish/datasets/CDD11/test"
OUT = "/scratch/p26cs0003/krish/datasets/CDD11/test_composite"
ENCTAP = "/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models"
# (A, B): mostly pairs that differ in ONE type, so the composite asks "where is that type?"
PAIRS = (
    ("haze", "low_haze"),            # where is low-light
    ("low", "low_haze"),             # where is haze
    ("rain", "haze_rain"),           # where is haze
    ("snow", "haze_snow"),           # where is haze
    ("low_rain", "low_haze_rain"),   # where is haze (in a triple)
    ("haze", "haze_rain"),           # where is rain
    ("low", "low_rain"),             # where is rain
    ("clear", "haze"),               # haze vs clean
    ("clear", "low"),                # low-light vs clean
    ("rain", "snow"),                # rain vs snow (texture types)
)


def types_of(setting):
    return set() if setting == "clear" else set(setting.split("_"))


def soft_mask(h, w, rng):
    """Seeded soft region mask in [0, 1]: smooth random field + random linear trend, thresholded, feathered."""
    sh, sw = -(-h // 8), -(-w // 8)
    field = cv2.GaussianBlur(rng.standard_normal((sh, sw)).astype(np.float32), (0, 0),
                             rng.uniform(0.08, 0.2) * min(sh, sw))
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    trend = np.cos(angle) * xx + np.sin(angle) * yy
    field = field / (field.std() + 1e-6) + rng.uniform(0.5, 1.5) * (trend - trend.mean()) / (trend.std() + 1e-6)
    field = cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)
    hard = (field > np.quantile(field, 1 - rng.uniform(0.3, 0.7))).astype(np.float32)
    return np.clip(cv2.GaussianBlur(hard, (0, 0), rng.uniform(4, 16)), 0, 1)


def build(args):
    test, out = Path(args.test_root), Path(args.out)
    scenes = sorted(p.name for p in Path(remap(str(test / "clear"))).glob("*.png"))[:args.scenes]
    rows, start = [], time.time()
    for a, b in PAIRS:
        group = f"{a}|{b}"
        (Path(remap(str(out / group.replace("|", "__")))) / "mask").mkdir(parents=True, exist_ok=True)
        for scene in scenes:
            img_a = cv2.imread(remap(str(test / a / scene)), cv2.IMREAD_COLOR).astype(np.float32)
            img_b = cv2.imread(remap(str(test / b / scene)), cv2.IMREAD_COLOR).astype(np.float32)
            if img_a.shape != img_b.shape:
                raise ValueError(f"{scene}: {a} {img_a.shape} != {b} {img_b.shape}")
            rng = np.random.default_rng(int.from_bytes(f"{group}/{scene}".encode(), "little") % (2 ** 63))
            m = soft_mask(img_a.shape[0], img_a.shape[1], rng)
            lq = np.clip(np.round(m[..., None] * img_a + (1 - m[..., None]) * img_b), 0, 255).astype(np.uint8)
            folder = out / group.replace("|", "__")
            lq_path, mask_path = folder / scene, folder / "mask" / scene
            cv2.imwrite(remap(str(lq_path)), lq)
            cv2.imwrite(remap(str(mask_path)), np.round(m * 255).astype(np.uint8))
            rows.append({"id": f"composite/{group}/{scene}", "setting": group, "lq_path": str(lq_path),
                         "gt_path": str(test / "clear" / scene), "mask_path": str(mask_path), "a": a, "b": b,
                         "diff_types": sorted(types_of(a) ^ types_of(b)), "area_a": round(float(m.mean()), 4)})
        print(json.dumps({"pair": group, "done": len(rows), "s": round(time.time() - start)}), flush=True)
    manifest = Path(remap(str(out / "manifest.jsonl")))
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"saved {len(rows)} composites, manifest {manifest}")


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    scores = torch.cat([pos, neg])
    ranks = torch.empty_like(scores)
    ranks[scores.argsort()] = torch.arange(1, len(scores) + 1, dtype=scores.dtype)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def check(args):
    from cache_conditions import AnalysisCopy
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnalysisCopy(str(ROOT / args.config), args.generator, args.extractor).to(device)
    rows = [json.loads(line) for line in open(remap(str(Path(args.out) / "manifest.jsonl")))]
    stats = defaultdict(lambda: defaultdict(list))
    start = time.time()
    for n, r in enumerate(rows):
        with torch.inference_mode():
            maps, logits = model(read_rgb_tensor(r["lq_path"])[None].to(device))
        p_map, p_img = maps.float().softmax(1).cpu(), logits.float().softmax(-1).cpu()
        m = torch.from_numpy(cv2.imread(remap(r["mask_path"]), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255)
        h, w = p_map.shape[-2:]
        m = F.pad(m[None, None], (0, w * 8 - m.shape[1], 0, h * 8 - m.shape[0]), mode="replicate")
        cover_a = F.avg_pool2d(m, 8)[0, 0]                                       # share of each cell from A
        for t in r["diff_types"]:
            i = TYPES.index(t)
            cover = cover_a if t in types_of(r["a"]) else 1 - cover_a            # share from the side WITH t
            pres = 1 - p_map[i, 0]
            pos, neg = pres[cover > 0.8], pres[cover < 0.2]
            if len(pos) < 16 or len(neg) < 16:
                continue
            g = float(1 - p_img[i, 0])
            n_cells = len(pos) + len(neg)
            s = stats[f"{r['setting']} [{t}]"]
            s["acc_map"].append(float(((pos > 0.5).sum() + (neg <= 0.5).sum()) / n_cells))
            s["acc_global"].append(float(((g > 0.5) * len(pos) + (g <= 0.5) * len(neg)) / n_cells))
            s["auc_map"].append(auc(pos, neg))
            s["presence_with"].append(float(pos.mean()))
            s["presence_without"].append(float(neg.mean()))
            s["image_presence"].append(g)
        if n % 200 == 0:
            print(json.dumps({"check": n, "of": len(rows), "s": round(time.time() - start)}), flush=True)
    summary = {k: {f: float(np.mean([x for x in v if x is not None])) for f, v in d.items()} | {"n": len(d["acc_map"])}
               for k, d in stats.items()}
    out = Path(remap(args.analysis_out)); out.mkdir(parents=True, exist_ok=True)
    (out / "composite_localization.json").write_text(json.dumps(summary, indent=1))
    print(f"\n{'pair [type that differs]':34s} {'n':>4s} {'acc map':>8s} {'acc glob':>8s} {'AUC':>6s} "
          f"{'pres with':>9s} {'without':>8s} {'img pres':>8s}")
    for k, s in summary.items():
        print(f"{k:34s} {s['n']:4d} {100 * s['acc_map']:7.1f}% {100 * s['acc_global']:7.1f}% {s['auc_map']:6.3f} "
              f"{s['presence_with']:9.3f} {s['presence_without']:8.3f} {s['image_presence']:8.3f}")
    print(f"saved {out / 'composite_localization.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "check"])
    ap.add_argument("--test_root", default=TEST)
    ap.add_argument("--out", default=OUT, help="composite root (SEV10D_REMAP applied)")
    ap.add_argument("--scenes", type=int, default=100, help="scenes per pair (of 200)")
    ap.add_argument("--config", default="options/sev10d/stage2_cdd_restormer_enctap.yml")
    ap.add_argument("--generator", default=f"{ENCTAP}/net_g_latest.pth")
    ap.add_argument("--extractor", default=f"{ENCTAP}/net_extractor_latest.pth")
    ap.add_argument("--analysis_out", default="/scratch/p26cs0003/krish/analysis/composites")
    args = ap.parse_args()
    build(args) if args.command == "build" else check(args)


if __name__ == "__main__":
    main()
