"""Load per-scene assets and serve snow masks deterministically (numpy/OpenCV only).
Asset refs are [pack, offset, nbytes] (see pack.py) or plain file paths."""
import json
from pathlib import Path

import cv2
import numpy as np

from .pack import PackReader

_READER = PackReader()


def read_rgb(ref):
    return _READER.read(ref, gray=False)


def read_gray(ref):
    return _READER.read(ref, gray=True)


class SnowMaskBank:
    """Masks listed in <assets>/snow_masks.jsonl (category S/M/L). A mask is flipped, scaled to cover the
    target (scale >= 1, jittered x[1, 1.2]) and randomly cropped, so flake size stays close to Snow100K's."""

    def __init__(self, assets_dir):
        self.refs = {c: [] for c in "SML"}
        for line in (Path(assets_dir) / "snow_masks.jsonl").open():
            rec = json.loads(line)
            self.refs[rec["category"]].append((rec["id"], rec["ref"]))
        if not all(self.refs.values()):
            raise FileNotFoundError(f"snow masks missing under {assets_dir}")
        self._cache = {}

    def _load(self, key, ref):
        if key not in self._cache:
            if len(self._cache) > 512:
                self._cache.clear()
            self._cache[key] = read_gray(ref)
        return self._cache[key]

    def __call__(self, category, h, w, rng):
        mask_id, ref = self.refs[category][int(rng.integers(len(self.refs[category])))]
        mask = self._load(mask_id, ref)
        if rng.integers(2):
            mask = mask[:, ::-1]
        mh, mw = mask.shape
        scale = max(h / mh, w / mw, 1.0) * float(rng.uniform(1.0, 1.2))
        mask = cv2.resize(np.ascontiguousarray(mask), (int(np.ceil(mw * scale)), int(np.ceil(mh * scale))),
                          interpolation=cv2.INTER_LINEAR)
        y = int(rng.integers(0, mask.shape[0] - h + 1))
        x = int(rng.integers(0, mask.shape[1] - w + 1))
        return np.ascontiguousarray(mask[y:y + h, x:x + w]), mask_id


def scene_assets(rec, snow_bank):
    clean = read_rgb(rec["clean"])
    assets = {"light": read_gray(rec["light"]), "snow_mask": snow_bank}
    if rec.get("depth"):
        assets["depth"] = read_gray(rec["depth"])
    return clean, assets
