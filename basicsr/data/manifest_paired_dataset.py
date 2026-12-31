"""Paired dataset over a JSONL manifest (mixed-degradation benchmark, scripts/mixdeg/build_mixdeg.py).

Row: {id, setting, lq_path, gt_path, ...}. Train: random gt_size crop + flips / 90-degree rotations
(basicsr paired_random_crop + augment). Val: the whole image. Every path goes through SEV10D_REMAP.
Returns lq, gt (float CHW in [0, 1]), lq_path, gt_path, setting.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils import data

from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils.registry import DATASET_REGISTRY

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sev10d.pack import remap  # noqa: E402

cv2.setNumThreads(1)


def read_rgb(path):
    img = cv2.imread(remap(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


@DATASET_REGISTRY.register()
class ManifestPairedDataset(data.Dataset):
    """opt: manifest, phase (train | val), gt_size, use_hflip, use_rot."""

    def __init__(self, opt):
        self.opt = opt
        self.phase = opt.get("phase", "train")
        self.gt_size = int(opt.get("gt_size", 256))
        with open(remap(opt["manifest"])) as handle:
            self.records = [json.loads(line) for line in handle if line.strip()]
        if not self.records:
            raise ValueError(f"empty manifest {opt['manifest']}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        gt, lq = read_rgb(r["gt_path"]), read_rgb(r["lq_path"])
        if self.phase == "train":
            gt, lq = paired_random_crop(gt, lq, self.gt_size, 1, r["gt_path"])
            gt, lq = augment([gt, lq], self.opt.get("use_hflip", True), self.opt.get("use_rot", True))
        return {
            "lq": torch.from_numpy(np.ascontiguousarray(lq.transpose(2, 0, 1))).float(),
            "gt": torch.from_numpy(np.ascontiguousarray(gt.transpose(2, 0, 1))).float(),
            "lq_path": r["lq_path"],
            "gt_path": r["gt_path"],
            "setting": r["setting"],
        }
