"""CDD-11 pairs with cached full-image severity logits (Stage 3b).

Every random training crop carries the logits of its *full* source image, which
is also what the analysis copy produces at test time, so train and test
conditions match.
"""
import json
import zlib
from pathlib import Path

import numpy as np
import torch
from torch.utils import data

from basicsr.data.severity_dcpt_dataset import _read_rgb, remap
from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils.registry import DATASET_REGISTRY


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

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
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

    def _map(self, record):
        t, k, h, w = record["map_shape"]
        raw = zlib.decompress(self.reader.read_bytes(*record["map"]))
        return np.frombuffer(raw, np.float16).reshape(t * k, h, w).astype(np.float32)

    def __getitem__(self, index):
        from basicsr.data.sev10d_dataset import MAP_CELL, augment_chw, random_crop_with_coords, shift_crop
        record = self.records[index]
        lq, gt = _read_rgb(record["lq_path"]), _read_rgb(record["gt_path"])
        cell_map = self._map(record)
        if self.phase == "train":
            gt, lq, top, left = random_crop_with_coords(gt, lq, self.gt_size)
            cells = self.gt_size // MAP_CELL
            cell_map = shift_crop(cell_map, top / MAP_CELL, left / MAP_CELL, cells, cells)
            (gt, lq), status = augment([gt, lq], self.opt.get("use_hflip", True), self.opt.get("use_rot", True),
                                       return_status=True)
            cell_map = augment_chw(cell_map, status)
        t, k = record["map_shape"][:2]
        return {
            "lq": torch.from_numpy(np.ascontiguousarray(lq.transpose(2, 0, 1))).float(),
            "gt": torch.from_numpy(np.ascontiguousarray(gt.transpose(2, 0, 1))).float(),
            "logits": torch.tensor(record["logits"], dtype=torch.float32),
            "map_logits": torch.from_numpy(np.ascontiguousarray(cell_map)).view(t, k, *cell_map.shape[-2:]),
            "setting": record["setting"],
            "lq_path": record["lq_path"],
        }
