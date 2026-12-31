"""Sev10D datasets: Stream A (real 10D pairs, DCPT data), Stream B (synthetic severity corpus), CDD-11.

Every sample returns 10-type vectors in sev10d.types.TYPES order:
  severity_bins (long, 0..3), type_labels (float, bins > 0), label_mask (float, 1 = label known),
  has_severity (bool; True only for Stream B).
Stream B images live in packs (sev10d/pack.py); Stream A / CDD-11 are plain files.
"""
import json
import random
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils import data

from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils.registry import DATASET_REGISTRY

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sev10d import aio, ops  # noqa: E402
from sev10d.fields import FIELD_TYPES  # noqa: E402
from sev10d.pack import PackReader, remap  # noqa: E402
from sev10d.types import CDD11_KNOWN, INDEX, TYPES  # noqa: E402

cv2.setNumThreads(1)   # each DataLoader worker decodes with one thread; parallelism comes from the workers

# Stream A: labels that are unreliable as "absent" for each real dataset (web JPEG / real sensor noise /
# heavy-rain veiling). DCPT's online DFWB degradations have every other label known.
STREAM_A_UNKNOWN = {
    "gopro": {"jpeg", "noise"}, "dpdd": {"jpeg", "noise"}, "ots": {"jpeg", "noise"},
    "rain13k": {"jpeg", "noise", "haze"}, "raintrainl": {"jpeg", "noise", "haze"}, "snow100k": {"jpeg", "noise"}, "lolv1": {"jpeg", "noise"},
}


def dcpt_online(kind, img, op, seed=None):
    """DCPT's on-the-fly degradations, applied AFTER cropping (as in DCPT's datasets)."""
    if kind == "noise" and "sigma_choice" in op:     # 3D / 5D benchmarks: fixed sigmas, clipped uint8 (sev10d/aio.py)
        return aio.add_noise(img, random.choice(op["sigma_choice"]), seed)
    if kind == "noise":                       # PairedImageDenoiseDataset: sigma ~ U[1,50], no clipping
        sigma = random.uniform(*op["sigma"])
        return (img + np.random.normal(0, sigma / 255.0, img.shape)).astype(np.float32)
    if kind == "jpeg":                        # PairedImageJPEGCARDataset: q ~ choice
        return ops.op_jpeg(img, random.choice(op["quality_choice"]))
    if kind == "mosaic":                      # PairedImageMosaicDataset
        return ops.op_mosaic(img)
    if kind == "inpaint":                     # PairedImageInpaintingDataset.inpainting
        h, w = img.shape[:2]
        mask = np.zeros((h, w, 3), np.uint8)
        for _ in range(random.randint(*op["lines"])):
            pts = np.array([[random.randint(0, w), random.randint(0, h)],
                            [random.randint(0, w), random.randint(0, h)]], np.int32).reshape(-1, 1, 2)
            mask = cv2.polylines(mask, [pts], False, (1, 1, 1), random.randint(*op["thickness"]))
        mask = mask.astype(np.float32)
        return np.clip(img + mask, 0, 1) if random.choice(["white", "black"]) == "white" else np.clip(img - mask, 0, 1)
    raise KeyError(kind)


MAP_CELL = ops.MAP_CELL
PRESENT_NO_BIN = 4      # dense target: type present in this cell, severity unknown (CDD-11 CutMix); presence-only


def shift_crop(chw, top, left, out_h, out_w):
    """Bilinear window of a cell-grid map at fractional cell offset (top, left) with edge clamping.
    With map cell (i, j) covering pixels [8i, 8i+8), the cells of an image crop starting at pixel
    (y0, x0) sit at map coordinates (y0/8 + k, x0/8 + l): an exact integer offset reduces to slicing."""
    c, h, w = chw.shape
    ys = np.clip(top + np.arange(out_h, dtype=np.float32), 0, h - 1)
    xs = np.clip(left + np.arange(out_w, dtype=np.float32), 0, w - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (ys - y0)[None, :, None], (xs - x0)[None, None, :]
    top_row = chw[:, y0][:, :, x0] * (1 - wx) + chw[:, y0][:, :, x1] * wx
    bottom_row = chw[:, y1][:, :, x0] * (1 - wx) + chw[:, y1][:, :, x1] * wx
    return (top_row * (1 - wy) + bottom_row * wy).astype(np.float32)


def augment_chw(chw, status):
    """Apply basicsr.data.transforms.augment's (hflip, vflip, rot90-transpose) status to a CxHxW map."""
    hflip, vflip, rot = status
    if hflip:
        chw = chw[:, :, ::-1]
    if vflip:
        chw = chw[:, ::-1, :]
    if rot:
        chw = chw.transpose(0, 2, 1)
    return np.ascontiguousarray(chw)


def random_crop_with_coords(gt, lq, size):
    """Same random draws as basicsr paired_random_crop (scale 1), but also returns the crop origin."""
    h, w = lq.shape[:2]
    if h < size or w < size:
        raise ValueError(f"image {h}x{w} smaller than crop {size}")
    top, left = random.randint(0, h - size), random.randint(0, w - size)
    return gt[top:top + size, left:left + size], lq[top:top + size, left:left + size], top, left


def read_cell_map(reader, ref, shape):
    """zlib(uint8 C x h x w) blob -> float32 [0, 1]."""
    raw = zlib.decompress(reader.read_bytes(*ref))
    return np.frombuffer(raw, np.uint8).reshape(shape).astype(np.float32) / 255.0


def dense_bins(strength, bins, mask, edges):
    """Per-location ordinal targets [T, h, w] (long; -1 = ignore) for one Stream B sample.

    strength: [channels, h, w] visible strength in [0, 1]; channels = edges['channels'] when the corpus stores it
    (v2 corpora add motion), else ops.SPATIAL_TYPES. Uniform types (noise, motion in v1,
    defocus, jpeg, mosaic) take the image bin everywhere. Spatial types: 0 where strength <= lo, ignored
    in (lo, hi), and present elsewhere with the LOCAL bin (strength cut at the corpus edges) or, for
    'global'-mode types, the image bin. Unknown labels (mask 0) are ignored where the type is not applied."""
    t_count = len(TYPES)
    _, h, w = strength.shape
    out = np.empty((t_count, h, w), np.int64)
    lo, hi = edges["presence_lo"], edges["presence_hi"]
    spatial = {t: i for i, t in enumerate(edges.get("channels") or ops.SPATIAL_TYPES)}
    for k, t in enumerate(TYPES):
        b = int(bins[k])
        if b == 0:
            out[k] = 0 if mask[k] > 0.5 else -1
            continue
        if t not in spatial:
            out[k] = b
            continue
        s = strength[spatial[t]]
        spec = edges["types"][t]
        if spec["mode"] == "local":
            e1, e2 = spec["edges"]
            present = np.where(s < e1, 1, np.where(s < e2, 2, 3))
        else:
            present = np.full_like(s, b, dtype=np.int64)
        out[k] = np.where(s <= lo, 0, np.where(s < hi, -1, present))
    return out


@DATASET_REGISTRY.register()
class Sev10DConditionedDataset(data.Dataset):
    """Stage 3 pairs + cached condition (scripts/sev10d/cache_conditions.py manifests).

    Row: {id, setting, lq_path, gt_path, cond: [pack, offset, nbytes], cond_shape: [29, h, w], global: [28]}.
    Train: the same random crop distribution as paired_random_crop; the condition map is sampled at the
    crop's exact (fractional) cell offset and receives the same flips / rotation as the image.
    Val: full image + full map."""

    def __init__(self, opt):
        self.opt = opt
        self.phase = opt.get("phase", "train")
        self.gt_size = int(opt.get("gt_size", 128))
        with Path(remap(opt["manifest"])).open() as handle:
            self.records = [json.loads(l) for l in handle if l.strip()]
        self.reader = PackReader()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        gt, lq = self.reader.read(r["gt_path"]), self.reader.read(r["lq_path"])
        cond = read_cell_map(self.reader, r["cond"], r["cond_shape"])
        if self.phase == "train":
            gt, lq, top, left = random_crop_with_coords(gt, lq, self.gt_size)
            cells = self.gt_size // MAP_CELL
            cond = shift_crop(cond, top / MAP_CELL, left / MAP_CELL, cells, cells)
            (gt, lq), status = augment([gt, lq], self.opt.get("use_hflip", True), self.opt.get("use_rot", True),
                                       return_status=True)
            cond = augment_chw(cond, status)
            gt, lq = np.ascontiguousarray(gt), np.ascontiguousarray(lq)
        return {
            "lq": torch.from_numpy(lq.transpose(2, 0, 1)).float().contiguous(),
            "gt": torch.from_numpy(gt.transpose(2, 0, 1)).float().contiguous(),
            "cond_map": torch.from_numpy(np.ascontiguousarray(cond)),
            "cond_global": torch.tensor(r["global"], dtype=torch.float32),
            "setting": r["setting"],
            "lq_path": r["lq_path"],
        }


@DATASET_REGISTRY.register()
class Sev10DDataset(data.Dataset):
    """opt: stream (A | B | cdd11), manifest, phase, gt_size, use_hflip, use_rot,
    optional exclude_settings (list of composition names to drop, e.g. hold-outs),
    optional include_datasets (keep only rows whose `dataset` is listed, e.g. a benchmark's own training sources).
    Dense supervision (Stream B only): map_manifest (data/maps/<split>.jsonl) + map_edges (map_edges.json).
    When dense maps are configured for ANY stream of a run, set `return_map: true` on every stream so all
    samples carry `severity_map` [T, gt_size/8, gt_size/8] (-1 = no dense label) and `has_map`."""

    def __init__(self, opt):
        self.opt = opt
        self.stream = opt["stream"]
        if self.stream not in ("A", "B", "cdd11"):
            raise ValueError("stream must be A, B or cdd11")
        self.source = {"A": "real", "B": "synthetic", "cdd11": "cdd11"}[self.stream]
        self.phase = opt.get("phase", "train")
        self.gt_size = int(opt.get("gt_size", 128))
        with Path(remap(opt["manifest"])).open() as handle:
            self.records = [json.loads(l) for l in handle if l.strip()]
        drop = set(opt.get("exclude_settings") or [])
        if drop:
            self.records = [r for r in self.records if "_".join(r.get("active_degradations", [])) not in drop]
        keep = set(opt.get("include_datasets") or [])
        if keep:
            unknown = keep - {r["dataset"] for r in self.records}
            if unknown:
                raise ValueError(f"include_datasets not in {opt['manifest']}: {sorted(unknown)}")
            self.records = [r for r in self.records if r["dataset"] in keep]
        if not self.records:
            raise ValueError(f"empty manifest {opt['manifest']}")
        self.reader = PackReader()
        self.maps, self.edges = None, None
        if opt.get("map_manifest"):
            if self.stream != "B":
                raise ValueError("dense maps exist only for Stream B")
            with Path(remap(opt["map_manifest"])).open() as handle:
                self.maps = {r["plan_id"]: r for r in (json.loads(l) for l in handle if l.strip())}
            self.edges = json.loads(Path(remap(opt["map_edges"])).read_text())
            missing = sum(r["plan_id"] not in self.maps for r in self.records)
            if missing:
                raise ValueError(f"{missing} records have no dense map in {opt['map_manifest']}")
        self.return_map = bool(opt.get("return_map", self.maps is not None))
        # Same-scene CutMix for the CDD-11 stream (Stage 2 analyzer; off by default -> identical random draws).
        self.cutmix_prob = float(opt.get("cutmix_prob", 0.0)) if self.phase == "train" else 0.0
        self.cutmix_area = tuple(opt.get("cutmix_area", (0.15, 0.6)))
        if self.cutmix_prob > 0:
            if self.stream != "cdd11" or not self.return_map or self.gt_size % MAP_CELL:
                raise ValueError("cutmix needs stream cdd11, return_map: true and gt_size divisible by 8")
            self.by_scene = {}
            for i, r in enumerate(self.records):
                self.by_scene.setdefault(r["gt_path"], []).append(i)
        self.last_cutmix = None
        # Stream B FIELD replay (2026-12-30, scripts/sev10d/render_field_corpus.py): with field_prob a Stream B
        # record is replaced by a pre-rendered patch of the same scene whose low / haze / rain / snow severity
        # varies in space (exact per-cell labels). field_only: keep only records that have a field patch and
        # always use it (field validation set). Off by default -> identical draws to the plain stream.
        self.fields = None
        self.field_prob = float(opt.get("field_prob", 0.0))
        self.field_only = bool(opt.get("field_only", False))
        if opt.get("field_manifest"):
            if self.stream != "B" or self.edges is None:
                raise ValueError("field_manifest needs stream B with map_manifest / map_edges")
            self.fields = {}
            with Path(remap(opt["field_manifest"])).open() as handle:
                for line in handle:
                    if line.strip():
                        f = json.loads(line)
                        self.fields.setdefault(f["plan_id"], []).append(f)
            if self.field_only:
                self.records = [r for r in self.records if r["plan_id"] in self.fields]
                if not self.records:
                    raise ValueError(f"no record of {opt['manifest']} has a field patch")
            self.field_band = float(opt.get("field_band", 0.02))
            self.snow_band = tuple(opt.get("snow_weight_band", (0.35, 0.65)))
        self.last_field = None

    def __len__(self):
        return len(self.records)

    def _field_targets(self, strength, weights, bins, mask, spec):
        """Per-cell targets [T, h, w] and image bins for a field patch.
        Non-field types: exactly dense_bins (stored bins). Field types (low / haze / rain / snow):
          presence from the visible strength (0 if <= presence_lo, ignored up to presence_hi);
          low / haze / rain: LOCAL bin from the strength (corpus edges), ignored within field_band of an edge;
          snow: its strength does not separate the bins, so the bin comes from the mask weight w of the cell
          (b1 if w >= hi, b0 if w <= lo, ignored between; a 0 endpoint there -> ignored).
        Image bin of a field type: 0 if no cell is present, else the local bin of the median present strength
        (= nearest corpus median, the edges being the midpoints); snow: the endpoint whose side holds the
        median present weight."""
        e = self.edges
        lo, hi = e["presence_lo"], e["presence_hi"]
        bins = bins.copy()
        for t, f in spec.items():
            k, i = INDEX[t], ops.SPATIAL_TYPES.index(t)
            s = strength[i]
            present = s >= hi
            if not present.any():
                bins[k] = 0
            elif t == "snow":
                wm = float(np.median(weights[FIELD_TYPES.index(t)][present]))
                b = f["b1"] if wm >= 0.5 else f["b0"]
                bins[k] = b if b > 0 else max(f["b0"], f["b1"])
            else:
                e1, e2 = e["types"][t]["edges"]
                m = float(np.median(s[present]))
                bins[k] = 1 if m < e1 else (2 if m < e2 else 3)
        target = dense_bins(strength, bins, mask, e)
        for t, f in spec.items():
            k, i = INDEX[t], ops.SPATIAL_TYPES.index(t)
            s = strength[i]
            out = np.where(s <= lo, 0, -1).astype(np.int64)
            present = s >= hi
            if t == "snow":
                w = weights[FIELD_TYPES.index(t)]
                lw, hw = self.snow_band
                b = np.where(w >= hw, f["b1"], np.where(w <= lw, f["b0"], -1))
                out = np.where(present, np.where(b > 0, b, -1), out)
            else:
                e1, e2 = e["types"][t]["edges"]
                local = np.where(s < e1, 1, np.where(s < e2, 2, 3))
                near = (np.abs(s - e1) < self.field_band) | (np.abs(s - e2) < self.field_band)
                out = np.where(present, np.where(near, -1, local), out)
            target[k] = out
        return target, bins

    def _field_item(self, r, f):
        gt, lq = self.reader.read(f["gt"]), self.reader.read(f["lq"])
        strength = read_cell_map(self.reader, f["strength"], f["strength_shape"])
        weights = read_cell_map(self.reader, f["weights"], f["weights_shape"])
        if self.phase == "train":
            cells, P = self.gt_size // MAP_CELL, gt.shape[0]
            if P < self.gt_size:
                raise ValueError(f"field patch {f['field_id']} ({P}) smaller than gt_size {self.gt_size}")
            cy = random.randint(0, (P - self.gt_size) // MAP_CELL)
            cx = random.randint(0, (gt.shape[1] - self.gt_size) // MAP_CELL)
            ys, xs = slice(cy * MAP_CELL, cy * MAP_CELL + self.gt_size), slice(cx * MAP_CELL, cx * MAP_CELL + self.gt_size)
            gt, lq = gt[ys, xs], lq[ys, xs]
            strength = strength[:, cy:cy + cells, cx:cx + cells]
            weights = weights[:, cy:cy + cells, cx:cx + cells]
            (gt, lq), status = augment([gt, lq], self.opt.get("use_hflip", True), self.opt.get("use_rot", True),
                                       return_status=True)
            strength, weights = augment_chw(strength, status), augment_chw(weights, status)
            gt, lq = np.ascontiguousarray(gt), np.ascontiguousarray(lq)
        bins, mask, _ = self._labels(r)
        target, bins = self._field_targets(strength, weights, bins, mask, f["field"])
        self.last_field = f["field_id"]
        out = {
            "lq": torch.from_numpy(lq.transpose(2, 0, 1)).float().contiguous(),
            "gt": torch.from_numpy(gt.transpose(2, 0, 1)).float().contiguous(),
            "severity_bins": torch.from_numpy(bins),
            "type_labels": torch.from_numpy((bins > 0).astype(np.float32)),
            "label_mask": torch.from_numpy(mask),
            "has_severity": torch.tensor(True, dtype=torch.bool),
            "lq_path": f"field:{f['field_id']}",
            "gt_path": r["scene_id"],
        }
        if self.return_map:
            out["severity_map"] = torch.from_numpy(np.ascontiguousarray(target))
            out["has_map"] = torch.tensor(True, dtype=torch.bool)
        return out

    def _cutmix_cdd(self, r, gt, lq):
        """CDD-11 same-scene CutMix with exact per-cell PRESENCE labels (severity unknown, as for all CDD-11).

        Crops the base pair, pastes a box (cutmix_area of the crop, aspect 1/2-2, edges on the 8 px cells) of
        ANOTHER setting of the same scene cropped at the same place; the clean image is shared, so GT is unchanged.
        Returns (gt, lq, target [T, cells, cells], type_labels union) or None when no partner fits.
        target: CDD-11 types -> 0 absent / PRESENT_NO_BIN present in that cell; other types -1 (unknown)."""
        options = [i for i in self.by_scene[r["gt_path"]] if self.records[i]["setting"] != r["setting"]]
        if not options:
            return None
        other = self.records[random.choice(options)]
        lq_b = self.reader.read(other["lq_path"])
        if lq_b.shape != gt.shape:
            lq_b = cv2.resize(lq_b, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
        gt, lq, top, left = random_crop_with_coords(gt, lq, self.gt_size)
        lq_b = lq_b[top:top + self.gt_size, left:left + self.gt_size]
        cells = self.gt_size // MAP_CELL
        area = random.uniform(*self.cutmix_area)
        aspect = np.exp(random.uniform(-np.log(2.0), np.log(2.0)))
        bh = min(cells, max(1, round(cells * np.sqrt(area * aspect))))
        bw = min(cells, max(1, round(cells * np.sqrt(area / aspect))))
        y0, x0 = random.randint(0, cells - bh), random.randint(0, cells - bw)
        lq = lq.copy()
        lq[y0 * MAP_CELL:(y0 + bh) * MAP_CELL, x0 * MAP_CELL:(x0 + bw) * MAP_CELL] = \
            lq_b[y0 * MAP_CELL:(y0 + bh) * MAP_CELL, x0 * MAP_CELL:(x0 + bw) * MAP_CELL]
        bins_a, mask, _ = self._labels(r)
        bins_b, _, _ = self._labels(other)
        box = np.zeros((cells, cells), bool)
        box[y0:y0 + bh, x0:x0 + bw] = True
        target = np.full((len(TYPES), cells, cells), -1, np.int64)
        for k in range(len(TYPES)):
            if mask[k] > 0.5:
                target[k] = np.where(box, bins_b[k] > 0, bins_a[k] > 0) * PRESENT_NO_BIN
        self.last_cutmix = (other, y0, x0, bh, bw, top, left)
        return gt, lq, target, np.maximum(bins_a, bins_b)

    def _labels(self, r):
        bins = np.zeros(len(TYPES), np.int64)
        mask = np.ones(len(TYPES), np.float32)
        if self.stream == "B":
            bins[:] = r["severity_bins"]
            mask[:] = r["label_mask"]
            return bins, mask, True
        active = r.get("active_degradations") or [p for p in r.get("setting", "").split("_") if p]
        for t in active:
            bins[INDEX[t]] = 1                      # presence only; severity is never fabricated
        if self.stream == "cdd11":
            mask[:] = [1.0 if t in CDD11_KNOWN else 0.0 for t in TYPES]
        else:
            for t in STREAM_A_UNKNOWN.get(r["dataset"], ()):
                if t not in active:
                    mask[INDEX[t]] = 0.0
        return bins, mask, False

    def __getitem__(self, index):
        r = self.records[index]
        online = None
        self.last_field = None
        if self.fields is not None and r["plan_id"] in self.fields and (
                self.field_only or (self.phase == "train" and random.random() < self.field_prob)):
            options = self.fields[r["plan_id"]]
            return self._field_item(r, options[random.randrange(len(options))] if self.phase == "train" else options[0])
        if self.stream == "B":
            lq = self.reader.read([r["image_pack"], r["image_offset"], r["image_nbytes"]])
            gt = self.reader.read(r["source_image"])
            lq_id, gt_id = f"{r['plan_id']}", r["scene_id"]
        else:
            gt = self.reader.read(r["gt_path"])
            if r.get("lq_path"):
                lq = self.reader.read(r["lq_path"])
                if lq.shape != gt.shape:
                    lq = cv2.resize(lq, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
            else:
                lq, online = gt.copy(), r["type"]
            lq_id, gt_id = str(r.get("lq_path") or f"online:{r.get('type')}"), str(r["gt_path"])
        strength = None
        if self.maps is not None:
            m = self.maps[r["plan_id"]]
            strength = read_cell_map(self.reader, (m["map_pack"], m["map_offset"], m["map_nbytes"]), m["map_shape"])
        mixed = None
        self.last_cutmix = None
        if self.cutmix_prob > 0 and online is None and random.random() < self.cutmix_prob:
            mixed = self._cutmix_cdd(r, gt, lq)
        if mixed is not None:
            gt, lq, target, mixed_bins = mixed
            (gt, lq), status = augment([gt, lq], self.opt.get("use_hflip", True), self.opt.get("use_rot", True),
                                       return_status=True)
            target = augment_chw(target, status)
            gt, lq = np.ascontiguousarray(gt), np.ascontiguousarray(lq)
        elif self.phase == "train":
            if strength is not None:
                gt, lq, top, left = random_crop_with_coords(gt, lq, self.gt_size)
                cells = self.gt_size // MAP_CELL
                strength = shift_crop(strength, top / MAP_CELL, left / MAP_CELL, cells, cells)
                (gt, lq), status = augment([gt, lq], self.opt.get("use_hflip", True), self.opt.get("use_rot", True),
                                           return_status=True)
                strength = augment_chw(strength, status)
            else:
                gt, lq = paired_random_crop(gt, lq, self.gt_size, 1, gt_id)
                gt, lq = augment([gt, lq], self.opt.get("use_hflip", True), self.opt.get("use_rot", True))
            gt, lq = np.ascontiguousarray(gt), np.ascontiguousarray(lq)
        if online is not None:
            # fixed noise at validation for benchmark rows (they carry an id); every other row is drawn as before
            seed = aio.seed_of(r) if self.phase != "train" and "id" in r else None
            lq = dcpt_online(online, gt, r["online_op"], seed)
        bins, mask, has_severity = self._labels(r)
        if mixed is not None:
            bins = mixed_bins                       # image level: a type is present if either region has it
        extra = {}
        if self.stream == "A":                      # DCPT baseline: flat 10-class label = degradation type
            # plain int, like ConcatDataset's default label, so mixed A/B batches collate
            extra["dataset_idx"] = INDEX[r["type"]]
        if self.return_map:
            if mixed is not None:
                extra["severity_map"] = torch.from_numpy(np.ascontiguousarray(target))
            elif strength is not None:
                extra["severity_map"] = torch.from_numpy(dense_bins(strength, bins, mask, self.edges))
            else:
                h, w = -(-gt.shape[0] // MAP_CELL), -(-gt.shape[1] // MAP_CELL)
                extra["severity_map"] = torch.full((len(TYPES), h, w), -1, dtype=torch.long)
            extra["has_map"] = torch.tensor(strength is not None or mixed is not None, dtype=torch.bool)
        return {
            **extra,
            "lq": torch.from_numpy(lq.transpose(2, 0, 1)).float().contiguous(),
            "gt": torch.from_numpy(gt.transpose(2, 0, 1)).float().contiguous(),
            "severity_bins": torch.from_numpy(bins),
            "type_labels": torch.from_numpy((bins > 0).astype(np.float32)),
            "label_mask": torch.from_numpy(mask),
            "has_severity": torch.tensor(has_severity, dtype=torch.bool),
            "lq_path": lq_id,
            "gt_path": gt_id,
        }
