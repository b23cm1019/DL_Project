"""CDD-11 pairs with cached full-image severity logits (Stage 3b).

Every random training crop carries the logits of its *full* source image, which
is also what the analysis copy produces at test time, so train and test
conditions match.
"""
import json
import math
import random
import zlib
from pathlib import Path

import numpy as np
import torch
from torch.utils import data

from basicsr.data.severity_dcpt_dataset import _read_rgb, remap
from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils.registry import DATASET_REGISTRY
from sev10d import aio


@DATASET_REGISTRY.register()
class SeverityConditionedPairedDataset(data.Dataset):
    def __init__(self, opt):
        self.opt = opt
        self.phase = opt.get("phase", "train")
        self.gt_size = int(opt.get("gt_size", 128))
        with Path(remap(opt["manifest"])).open() as handle:   # image paths inside go through _read_rgb -> remap
            self.records = [json.loads(line) for line in handle if line.strip()]
        if not self.records:
            raise ValueError(f"Empty manifest: {opt['manifest']}")
        if "logits" not in self.records[0]:
            raise ValueError("Manifest lacks cached logits; run cache_severity_full_conditions.py")
        # 3D / 5D benchmarks (sev10d/aio.py): training visits `repeat` rows that often per epoch; rows without an
        # lq_path get their noise online. CDD-11 manifests have neither, so index i is record i as before.
        self.order = [i for i, r in enumerate(self.records)
                      for _ in range(int(r.get("repeat", 1)) if self.phase == "train" else 1)]
        self.has_online = any(aio.is_online(r) for r in self.records)

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        if self.has_online:
            raise ValueError("online-noise rows need SeverityMapConditionedPairedDataset")
        record = self.records[self.order[index]]
        lq, gt = _read_rgb(record["lq_path"]), _read_rgb(record["gt_path"])
        # Arm P1 (image_stats: true): per-channel mean / std of the FULL degraded image, taken before the crop
        # (flips / rotations do not change them); same as image_colour_stats() of the whole image at test time.
        stats = None
        if self.opt.get("image_stats", False):
            flat = lq.reshape(-1, lq.shape[-1]).astype(np.float64)
            stats = torch.tensor(np.concatenate([flat.mean(0), flat.std(0)]), dtype=torch.float32)
        if self.phase == "train":
            gt, lq = paired_random_crop(gt, lq, self.gt_size, 1, record["lq_path"])
            gt, lq = augment([gt, lq], self.opt.get("use_hflip", True), self.opt.get("use_rot", True))
        sample = {
            "lq": torch.from_numpy(lq.transpose(2, 0, 1).copy()).float(),
            "gt": torch.from_numpy(gt.transpose(2, 0, 1).copy()).float(),
            "logits": torch.tensor(record["logits"], dtype=torch.float32),
            "setting": record["setting"],
            "lq_path": record["lq_path"],
        }
        if stats is not None:
            sample["image_stats"] = stats
        return sample


@DATASET_REGISTRY.register()
class SeverityMapConditionedPairedDataset(SeverityConditionedPairedDataset):
    """S1 of the Plan B signal ablation: CDD-11 pairs + cached image logits + cached full-image MAP logits.

    Manifest rows from scripts/sev10d/cache_logits.py: {..., logits: [T][K], map: [pack, offset, nbytes],
    map_shape: [T, K, h, w]} (fp16, zlib). Train: the same crop draws as paired_random_crop (so S0/S1/D0 see the
    same crop distribution); the map is sampled at the crop's exact cell offset (map cell (i, j) covers pixels
    [8i, 8i+8) x [8j, 8j+8)) and gets the same flips / rotation as the image. Val: full image + full map.
    """

    def __init__(self, opt):
        super().__init__(opt)
        if "map" not in self.records[0]:
            raise ValueError("Manifest lacks cached maps; run scripts/sev10d/cache_logits.py")
        from sev10d.pack import PackReader
        self.reader = PackReader()
        # V3 CutMix (train only; off by default, so V1 / V2 / S1 draw exactly the same random numbers as before)
        self.cutmix_prob = float(opt.get("cutmix_prob", 0.0)) if self.phase == "train" else 0.0
        self.cutmix_scene = opt.get("cutmix_scene", "same")
        self.cutmix_area = tuple(opt.get("cutmix_area", (0.15, 0.6)))
        if self.cutmix_scene not in ("same", "cross"):
            raise ValueError(f"cutmix_scene must be 'same' or 'cross', got {self.cutmix_scene!r}")
        if self.cutmix_prob > 0:
            if self.has_online:
                raise ValueError("cutmix is not defined for manifests with online noise (3D / 5D benchmarks)")
            if self.gt_size % 8:
                raise ValueError(f"cutmix needs gt_size divisible by the 8 px map cell, got {self.gt_size}")
            self.by_scene = {}
            for i, r in enumerate(self.records):
                self.by_scene.setdefault(r["gt_path"], []).append(i)
            if self.cutmix_scene == "same" and max(len(v) for v in self.by_scene.values()) < 2:
                raise ValueError("cutmix_scene 'same' needs several settings per scene in the manifest")

    def _map(self, record):
        t, k, h, w = record["map_shape"]
        raw = zlib.decompress(self.reader.read_bytes(*record["map"]))
        return np.frombuffer(raw, np.float16).reshape(t * k, h, w).astype(np.float32)

    def _cutmix(self, record, full_hw, lq, gt, cell_map, logits, top, left):
        """Paste a cell-aligned box of a second CDD-11 image into the crop, with its cached map cells.

        same:  another setting of the SAME scene, cropped at the same (top, left). Both share one clean image, so
               the GT is unchanged and the box edge is a degradation edge, not a content edge.
        cross: a random image of another scene, cropped at its own origin; its GT box is pasted too.
        The box edges sit on multiples of 8 px of the crop, i.e. on the crop's map cells (shift_crop places crop cell
        (k, l) at pixels [8k, 8k+8) x [8l, 8l+8) of the crop), so each cell's cached map comes from exactly one source.
        Image-level logits: log of the area-weighted mixture of the two images' per-type bin probabilities.
        """
        from basicsr.data.sev10d_dataset import MAP_CELL, random_crop_with_coords, shift_crop
        cells = self.gt_size // MAP_CELL
        if self.cutmix_scene == "same":
            options = [i for i in self.by_scene[record["gt_path"]] if self.records[i]["setting"] != record["setting"]]
            if not options:
                return lq, gt, cell_map, logits
            other = self.records[random.choice(options)]
            lq_b = _read_rgb(other["lq_path"])
            if lq_b.shape[:2] != full_hw:
                return lq, gt, cell_map, logits
            lq_b = lq_b[top:top + self.gt_size, left:left + self.gt_size]
            gt_b = None
            map_b = shift_crop(self._map(other), top / MAP_CELL, left / MAP_CELL, cells, cells)
        else:
            while True:
                other = self.records[random.randrange(len(self.records))]
                if other["gt_path"] != record["gt_path"]:
                    break
            gt_b, lq_b, top_b, left_b = random_crop_with_coords(
                _read_rgb(other["gt_path"]), _read_rgb(other["lq_path"]), self.gt_size)
            map_b = shift_crop(self._map(other), top_b / MAP_CELL, left_b / MAP_CELL, cells, cells)
        area = random.uniform(*self.cutmix_area)
        aspect = math.exp(random.uniform(-math.log(2.0), math.log(2.0)))        # box h / w in [1/2, 2]
        bh = min(cells, max(1, round(cells * math.sqrt(area * aspect))))
        bw = min(cells, max(1, round(cells * math.sqrt(area / aspect))))
        y0, x0 = random.randint(0, cells - bh), random.randint(0, cells - bw)
        cy, cx = slice(y0, y0 + bh), slice(x0, x0 + bw)
        py, px = slice(y0 * MAP_CELL, (y0 + bh) * MAP_CELL), slice(x0 * MAP_CELL, (x0 + bw) * MAP_CELL)
        lq = lq.copy()
        lq[py, px] = lq_b[py, px]
        if gt_b is not None:
            gt = gt.copy()
            gt[py, px] = gt_b[py, px]
        cell_map = cell_map.copy()
        cell_map[:, cy, cx] = map_b[:, cy, cx]
        frac = bh * bw / float(cells * cells)
        self.last_cutmix = (other, y0, x0, bh, bw) + ((top, left) if gt_b is None else (top_b, left_b))

        def probs(z):
            z = np.asarray(z, np.float64)
            e = np.exp(z - z.max(-1, keepdims=True))
            return e / e.sum(-1, keepdims=True)

        mixed = (1 - frac) * probs(logits) + frac * probs(other["logits"])
        return lq, gt, cell_map, np.log(np.maximum(mixed, 1e-8)).astype(np.float32)

    def __getitem__(self, index):
        from basicsr.data.sev10d_dataset import MAP_CELL, augment_chw, random_crop_with_coords, shift_crop
        record = self.records[self.order[index]]
        online = aio.is_online(record)
        gt = _read_rgb(record["gt_path"])
        if not online:
            lq = _read_rgb(record["lq_path"])
        else:                                   # train: noise is drawn after the crop, below; val: the cached draw
            lq = gt if self.phase == "train" else aio.add_noise(gt, aio.sigma_of(record), aio.seed_of(record))
        cell_map = self._map(record)
        logits = record["logits"]
        self.last_cutmix = None                 # (partner record, y0, x0, bh, bw, top, left) for scripts/sev10d/check_cutmix.py
        if self.phase == "train":
            full_hw = lq.shape[:2]
            if min(full_hw) < self.gt_size:     # 105 OTS pairs are 242 px high: reflect-pad bottom / right (the map
                pad = [(0, max(0, self.gt_size - n)) for n in full_hw] + [(0, 0)]      # clamps at its last cell)
                gt, lq = np.pad(gt, pad, mode="reflect"), np.pad(lq, pad, mode="reflect")
            gt, lq, top, left = random_crop_with_coords(gt, lq, self.gt_size)
            cells = self.gt_size // MAP_CELL
            cell_map = shift_crop(cell_map, top / MAP_CELL, left / MAP_CELL, cells, cells)
            if self.cutmix_prob > 0 and random.random() < self.cutmix_prob:
                lq, gt, cell_map, logits = self._cutmix(record, full_hw, lq, gt, cell_map, logits, top, left)
            (gt, lq), status = augment([gt, lq], self.opt.get("use_hflip", True), self.opt.get("use_rot", True),
                                       return_status=True)
            cell_map = augment_chw(cell_map, status)
            if online:
                lq = aio.add_noise(gt, aio.sigma_of(record))
        t, k = record["map_shape"][:2]
        return {
            "lq": torch.from_numpy(np.ascontiguousarray(lq.transpose(2, 0, 1))).float(),
            "gt": torch.from_numpy(np.ascontiguousarray(gt.transpose(2, 0, 1))).float(),
            "logits": torch.as_tensor(np.asarray(logits, np.float32)),
            "map_logits": torch.from_numpy(np.ascontiguousarray(cell_map)).view(t, k, *cell_map.shape[-2:]),
            "setting": record["setting"],
            "lq_path": record["lq_path"] or record["id"],
        }
