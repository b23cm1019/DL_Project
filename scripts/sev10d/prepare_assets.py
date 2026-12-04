#!/usr/bin/env python3
"""Phase 3: per-scene assets for Stream B rendering, stored in packs (see sev10d/pack.py).

  clean.pack   working copy, long side = min(native, 720), INTER_AREA downscale only, lossless PNG
  light.pack   max-RGB + Gaussian(sigma=3) illumination guide (LIME initial estimate; logged substitute)
  depth.pack   MiDaS DPT_Large, min-max normalised inverse depth (near = bright), haze-eligible scenes only
  snow.pack    masks recovered from Snow100K TRAINING pairs not used as Stream B scenes:
               x = y(1 - z) + z  =>  z = (x - y)/(1 - y); binned S/M/L by coverage tercile
Writes assets/source_assets.jsonl (refs = [pack, offset, nbytes]), assets/snow_masks.jsonl and
assets/asset_provenance.json. Non-overwriting.
"""
import argparse
import hashlib
import json
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sev10d.pack import PackReader, PackWriter, encode_png  # noqa: E402

MAX_SIDE = 720
STD = Path("/scratch/p26cs0003/krish/datasets/standard")


def clean_and_light(rec):
    img = cv2.imread(rec["path"], cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    light = cv2.GaussianBlur(img.max(axis=2).astype(np.float32) / 255.0, (0, 0), 3.0)
    light = np.clip(np.clip(light, 1e-3, 1.0) * 255.0, 0, 255).astype(np.uint8)
    return rec["scene_id"], encode_png(rgb), encode_png(light), img.shape[1], img.shape[0]


def recover_snow_mask(job):
    syn_path, gt_path = job
    x = cv2.imread(syn_path, cv2.IMREAD_COLOR)
    y = cv2.imread(gt_path, cv2.IMREAD_COLOR)
    if x is None or y is None or x.shape != y.shape:
        return None
    x, y = x.astype(np.float32) / 255.0, y.astype(np.float32) / 255.0
    den = (1.0 - y).sum(2)
    z = np.clip((x - y).sum(2) / np.maximum(den, 1e-3), 0, 1)
    unreliable = den < 0.3                      # near-white background: alpha not identifiable
    z8 = (z * 255).astype(np.uint8)
    if unreliable.any():
        z8 = cv2.inpaint(z8, unreliable.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    z8[z8 < 13] = 0                             # suppress JPEG residue (< 0.05)
    return Path(syn_path).stem, encode_png(z8), float(z8.mean() / 255.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--snow-masks", type=int, default=9000)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--fake-depth", action="store_true", help="dry-run only: vertical-gradient depth, no GPU")
    args = parser.parse_args()
    assets = args.root / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    if (assets / "asset_provenance.json").exists():
        raise FileExistsError("asset provenance exists; assets are frozen")
    sources = [json.loads(l) for l in (args.root / "sources/sources_v1.jsonl").open()]

    clean_w, light_w = PackWriter(assets / "clean.pack"), PackWriter(assets / "light.pack")
    refs = {}
    with Pool(args.workers) as pool:
        for n, (sid, c_png, l_png, w, h) in enumerate(pool.imap(clean_and_light, sources, chunksize=16), 1):
            refs[sid] = {"clean": [str((assets / "clean.pack").resolve()), *clean_w.add_bytes(c_png)],
                         "light": [str((assets / "light.pack").resolve()), *light_w.add_bytes(l_png)],
                         "width": w, "height": h, "depth": None}
            if n % 2000 == 0:
                print(json.dumps({"stage": "clean+light", "done": n, "of": len(sources)}), flush=True)
    clean_w.close()
    light_w.close()

    # ---- snow masks from unused Snow100K training pairs
    used = {Path(r["path"]).name for r in sources if r["dataset"] == "snow100k"}
    gt_dir, syn_dir = STD / "Snow100K/train/gt", STD / "Snow100K/train_syn/synthetic"
    names = sorted(p.name for p in syn_dir.iterdir() if p.name not in used and (gt_dir / p.name).is_file())
    random.Random(f"{args.seed}|snowmask").shuffle(names)
    with Pool(args.workers) as pool:
        masks = [m for m in pool.imap(recover_snow_mask, [(str(syn_dir / n), str(gt_dir / n)) for n in names[:args.snow_masks]],
                                      chunksize=16) if m is not None and m[2] >= 0.005]
    cover = np.array([m[2] for m in masks])
    t1, t2 = (float(q) for q in np.quantile(cover, [1 / 3, 2 / 3]))
    snow_w = PackWriter(assets / "snow.pack")
    with (assets / "snow_masks.jsonl").open("w") as handle:
        for stem, png, c in masks:
            cat = "S" if c < t1 else ("M" if c < t2 else "L")
            handle.write(json.dumps({"id": stem, "category": cat, "coverage": round(c, 5),
                                     "ref": [str((assets / "snow.pack").resolve()), *snow_w.add_bytes(png)]}) + "\n")
    snow_w.close()
    snow_info = {"masks": len(masks), "coverage_terciles": [t1, t2],
                 "mean_coverage": {"S": float(cover[cover < t1].mean()), "M": float(cover[(cover >= t1) & (cover < t2)].mean()),
                                   "L": float(cover[cover >= t2].mean())}}
    print(json.dumps({"stage": "snow_masks", **snow_info}), flush=True)

    # ---- depth for haze-eligible scenes
    depth_ids = [r["scene_id"] for r in sources if "haze" in r["allowed"]]
    depth_w = PackWriter(assets / "depth.pack")
    reader = PackReader()
    if args.fake_depth:
        for sid in depth_ids:
            h, w = refs[sid]["height"], refs[sid]["width"]
            d = np.linspace(255, 0, h, dtype=np.float32)[:, None].repeat(w, 1).astype(np.uint8)
            refs[sid]["depth"] = [str((assets / "depth.pack").resolve()), *depth_w.add_png(d)]
        depth_info = {"model": "FAKE vertical gradient (dry run only)"}
    else:
        import torch
        os.environ.setdefault("TORCH_HOME", str(args.root / "torch_cache"))
        model = torch.hub.load("intel-isl/MiDaS", "DPT_Large").cuda().eval()
        transform = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform
        for n, sid in enumerate(depth_ids, 1):
            rgb = (reader.read(refs[sid]["clean"]) * 255).round().astype(np.uint8)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                pred = model(transform(rgb).cuda())
            pred = torch.nn.functional.interpolate(pred.unsqueeze(1).float(), size=rgb.shape[:2], mode="bicubic",
                                                   align_corners=False).squeeze().cpu().numpy()
            d = (pred - pred.min()) / max(float(pred.max() - pred.min()), 1e-6)
            refs[sid]["depth"] = [str((assets / "depth.pack").resolve()),
                                  *depth_w.add_png(np.clip(d * 255.0, 0, 255).astype(np.uint8))]
            if n % 1000 == 0:
                print(json.dumps({"stage": "depth", "done": n, "of": len(depth_ids)}), flush=True)
        depth_info = {"model": "MiDaS DPT_Large (torch.hub intel-isl/MiDaS)", "scenes": len(depth_ids),
                      "convention": "min-max normalised inverse depth, near = bright"}
    depth_w.close()

    with (assets / "source_assets.jsonl").open("w") as handle:
        for r in sources:
            handle.write(json.dumps({"scene_id": r["scene_id"], **refs[r["scene_id"]]}, sort_keys=True) + "\n")
    prov = {"schema": "sev10d_assets_v1", "working_resolution": f"long side min(native, {MAX_SIDE}), INTER_AREA, never upscaled",
            "light": "max-RGB + Gaussian sigma 3 (LIME initial estimate; substitute for LIME/RetinexFormer)",
            "depth": depth_info, "snow_masks": snow_info,
            "snow_mask_method": "z = sum_c(x - y) / sum_c(1 - y); unreliable (sum_c(1-y) < 0.3) inpainted; z < 0.05 -> 0; "
                                "pairs are Snow100K training images NOT used as Stream B scenes",
            "storage": "packs: clean.pack, light.pack, depth.pack, snow.pack (refs = [pack, offset, nbytes])",
            "sources_sha256": hashlib.sha256((args.root / "sources/sources_v1.jsonl").read_bytes()).hexdigest()}
    (assets / "asset_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
