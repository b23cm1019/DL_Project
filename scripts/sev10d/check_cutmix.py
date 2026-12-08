#!/usr/bin/env python3
"""Pre-launch check of V3's CutMix data path on THIS server's logits cache (CPU, ~5-10 min). Run before V3.

  python scripts/sev10d/check_cutmix.py --config options/cdd_experiments/sev10d_crop256/restormer_s1_enctap_map_c256b16_fft05_cutmix_500k.yml

1. off = unchanged   cutmix_prob 0 gives exactly the crop / map / logits of the old code path (V1 / V2 samples)
2. exact paste       for --n mixed samples: inside the box, LQ and map = the partner's crop at the same place;
                     outside = the base image; GT untouched (same scene); partner = other setting, same clean image;
                     box edges on 8 px; area within cutmix_area; logits = log of the area-weighted probability mix
3. loader speed      seconds per batch_size_per_gpu batch, num_worker_per_gpu workers, CutMix off vs the config's
4. pictures          --save examples: LQ | GT | low / haze / rain / snow presence of the map (box in green)
Flips / rotations are switched off for 1, 2 and 4 (they are applied after the mix, to image and map alike, by the
same code as S1 / V1 / V2) and on for 3.
Exit code 1 if any check fails.
"""
import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import basicsr.data.severity_conditioned_paired_dataset as mod  # noqa: E402
from basicsr.data.sev10d_dataset import MAP_CELL, random_crop_with_coords, shift_crop  # noqa: E402
from sev10d.pack import remap  # noqa: E402
from sev10d.types import TYPES  # noqa: E402


def probs(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=200, help="mixed samples checked exactly")
    ap.add_argument("--batches", type=int, default=20, help="loader batches timed per setting (0 = skip)")
    ap.add_argument("--save", default="/scratch/p26cs0003/krish/analysis/cutmix_check", help="'' = no pictures")
    args = ap.parse_args()
    opt = yaml.safe_load(open(args.config))
    train = dict(opt["datasets"]["train"], phase="train")
    size, cells = int(train["gt_size"]), int(train["gt_size"]) // MAP_CELL
    lo, hi = train.get("cutmix_area", (0.15, 0.6))
    fails = []

    def check(ok, msg):
        if not ok:
            fails.append(msg)
            if len(fails) <= 10:
                print("  FAIL", msg)

    real_augment = mod.augment
    mod.augment = lambda imgs, *a, **k: (imgs, (False, False, False))
    off = mod.SeverityMapConditionedPairedDataset(dict(train, cutmix_prob=0.0))
    on = mod.SeverityMapConditionedPairedDataset(dict(train, cutmix_prob=1.0))
    print(f"manifest rows {len(on.records)}, scenes {len(on.by_scene)}, settings per scene "
          f"{sorted({len(v) for v in on.by_scene.values()})}, scene mode {on.cutmix_scene}")

    # 1. CutMix off = the old path
    for idx in random.Random(1).sample(range(len(off.records)), 20):
        rec = off.records[idx]
        random.seed(idx)
        s = off[idx]
        random.seed(idx)
        gt, lq, top, left = random_crop_with_coords(mod._read_rgb(rec["gt_path"]), mod._read_rgb(rec["lq_path"]), size)
        ref_map = shift_crop(off._map(rec), top / MAP_CELL, left / MAP_CELL, cells, cells)
        check(np.array_equal(s["lq"].numpy(), lq.transpose(2, 0, 1)) and np.array_equal(s["gt"].numpy(), gt.transpose(2, 0, 1))
              and np.array_equal(s["map_logits"].numpy().reshape(ref_map.shape), ref_map)
              and torch.equal(s["logits"], torch.tensor(rec["logits"], dtype=torch.float32)), f"off-path differs at {idx}")
    print(f"1. CutMix off == old path on 20 samples: {'ok' if not fails else 'FAILED'}")

    # 2. exact paste
    n_before, areas, pairs = len(fails), [], {}
    for idx in random.Random(2).sample(range(len(on.records)), args.n):
        rec = on.records[idx]
        random.seed(idx)
        s = on[idx]
        other, y0, x0, bh, bw, tb, lb = on.last_cutmix
        random.seed(idx)
        gt, lq, top, left = random_crop_with_coords(mod._read_rgb(rec["gt_path"]), mod._read_rgb(rec["lq_path"]), size)
        map_a = shift_crop(on._map(rec), top / MAP_CELL, left / MAP_CELL, cells, cells)
        map_b = shift_crop(on._map(other), tb / MAP_CELL, lb / MAP_CELL, cells, cells)
        lq_b = mod._read_rgb(other["lq_path"])[tb:tb + size, lb:lb + size]
        box = np.zeros((size, size), bool)
        box[y0 * MAP_CELL:(y0 + bh) * MAP_CELL, x0 * MAP_CELL:(x0 + bw) * MAP_CELL] = True
        cbox = np.zeros((cells, cells), bool)
        cbox[y0:y0 + bh, x0:x0 + bw] = True
        out_lq, out_map = s["lq"].numpy().transpose(1, 2, 0), s["map_logits"].numpy().reshape(map_a.shape)
        check(np.array_equal(out_lq[box], lq_b[box]) and np.array_equal(out_lq[~box], lq[~box]), f"LQ paste wrong at {idx}")
        check(np.array_equal(out_map[:, cbox], map_b[:, cbox]) and np.array_equal(out_map[:, ~cbox], map_a[:, ~cbox]),
              f"map paste wrong at {idx}")
        if on.cutmix_scene == "same":
            check(np.array_equal(s["gt"].numpy().transpose(1, 2, 0), gt), f"GT changed at {idx}")
            check(other["gt_path"] == rec["gt_path"] and other["setting"] != rec["setting"], f"bad partner at {idx}")
            check((tb, lb) == (top, left), f"partner cropped elsewhere at {idx}")
        frac = bh * bw / cells ** 2
        areas.append(frac)
        check(lo - 1.5 / cells <= frac <= hi + 1.5 / cells, f"area {frac:.3f} outside [{lo}, {hi}] at {idx}")
        mix = np.log(np.maximum((1 - frac) * probs(rec["logits"]) + frac * probs(other["logits"]), 1e-8))
        check(np.allclose(s["logits"].numpy(), mix, atol=1e-5), f"logits mix wrong at {idx}")
        key = f"{rec['setting']}<-{other['setting']}"
        pairs[key] = pairs.get(key, 0) + 1
    print(f"2. exact paste on {args.n} mixed samples: {'ok' if len(fails) == n_before else 'FAILED'}; "
          f"area mean {np.mean(areas):.3f} [{min(areas):.3f}, {max(areas):.3f}]; {len(pairs)} distinct setting pairs")
    # 3. loader speed (real flips / rotations)
    if args.batches:
        mod.augment = real_augment
        dl = opt["dataloader"]
        for prob in (0.0, float(train.get("cutmix_prob", 0.0))):
            ds = mod.SeverityMapConditionedPairedDataset(dict(train, cutmix_prob=prob))
            loader = torch.utils.data.DataLoader(ds, batch_size=dl["batch_size_per_gpu"], shuffle=True,
                                                 num_workers=dl["num_worker_per_gpu"], drop_last=True)
            it = iter(loader)
            next(it)                                      # worker start-up
            t = time.time()
            for _ in range(args.batches):
                next(it)
            print(f"3. loader, cutmix_prob {prob}: {(time.time() - t) / args.batches:.3f} s per batch of "
                  f"{dl['batch_size_per_gpu']} ({dl['num_worker_per_gpu']} workers)")
            del it, loader
        mod.augment = lambda imgs, *a, **k: (imgs, (False, False, False))

    # 4. pictures
    if args.save:
        import cv2
        out = Path(remap(args.save))
        out.mkdir(parents=True, exist_ok=True)
        for idx in random.Random(3).sample(range(len(on.records)), 8):
            random.seed(idx)
            s = on[idx]
            other, y0, x0, bh, bw = on.last_cutmix[:5]
            lq = (s["lq"].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8).copy()
            gt = (s["gt"].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
            pres = 1 - s["map_logits"].softmax(1)[:, 0]   # [T, h, w] presence
            tiles = [lq, gt]
            for t in ("low", "haze", "rain", "snow"):
                p = cv2.resize(pres[TYPES.index(t)].numpy(), (size, size), interpolation=cv2.INTER_NEAREST)
                tile = cv2.cvtColor((p * 255).round().astype(np.uint8), cv2.COLOR_GRAY2RGB)
                cv2.putText(tile, t, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 80, 80), 2)
                tiles.append(tile)
            for tile in tiles[:1] + tiles[2:]:
                cv2.rectangle(tile, (x0 * MAP_CELL, y0 * MAP_CELL), ((x0 + bw) * MAP_CELL - 1, (y0 + bh) * MAP_CELL - 1),
                              (0, 255, 0), 1)
            name = f"{idx:05d}_{on.records[idx]['setting']}__in_box_{other['setting']}.png"
            cv2.imwrite(str(out / name), cv2.cvtColor(np.concatenate(tiles, 1), cv2.COLOR_RGB2BGR))
        print(f"4. 8 example strips (LQ | GT | low / haze / rain / snow presence; box in green) in {out}")

    print(f"\n{'ALL CHECKS PASSED' if not fails else f'{len(fails)} CHECK(S) FAILED'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
