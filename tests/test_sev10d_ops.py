"""Unit tests for sev10d operators. Run: python -m pytest -q tests/test_sev10d_ops.py  (or python tests/test_sev10d_ops.py)."""
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from sev10d import ops  # noqa: E402
from sev10d.types import TYPES, all_mixes, RENDER_ORDER, PRESENCE_ONLY  # noqa: E402

CFG = yaml.safe_load((REPO / "options/sev10d/severity_bins_v1.yml").open())
SAMPLE = Path("/scratch/p26cs0003/krish/datasets/standard/DFWB/BSD400/100007.jpg")


def _image():
    if SAMPLE.is_file():
        img = cv2.cvtColor(cv2.imread(str(SAMPLE)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    else:  # deterministic textured fallback
        y, x = np.mgrid[0:240, 0:320] / 40.0
        img = np.stack([0.5 + 0.4 * np.sin(x), 0.5 + 0.4 * np.cos(y), 0.5 + 0.3 * np.sin(x + y)], -1).astype(np.float32)
    h, w = img.shape[:2]
    light = cv2.GaussianBlur(img.max(axis=2), (0, 0), 3.0)
    depth = cv2.GaussianBlur(np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None].repeat(w, 1), (0, 0), 2.0)
    return img, light, depth


def _assets(light, depth):
    def snow_mask(category, h, w, rng):
        density = {"S": 0.002, "M": 0.005, "L": 0.01}[category]
        m = (rng.random((h, w)) < density).astype(np.float32)
        m = cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3))), (5, 5), 1.0)
        return np.clip(m * 3, 0, 1), f"synthetic_{category}"
    return {"light": light, "depth": depth, "snow_mask": snow_mask}


def test_mix_count_and_rules():
    mixes = all_mixes()
    assert len(mixes) == 141
    assert len(set(mixes)) == 141
    by_k = {k: sum(len(m) == k for m in mixes) for k in range(1, 6)}
    assert by_k == {1: 10, 2: 26, 3: 44, 4: 41, 5: 20}
    for m in mixes:
        assert list(m) == [t for t in RENDER_ORDER if t in m]


def test_shape_range_determinism():
    img, light, depth = _image()
    assets = _assets(light, depth)
    for kind in TYPES:
        out1, p1 = ops.render(img, (kind,), {kind: 2 if kind != "mosaic" else 1}, np.random.default_rng(7), CFG, assets)
        out2, p2 = ops.render(img, (kind,), {kind: 2 if kind != "mosaic" else 1}, np.random.default_rng(7), CFG, assets)
        assert out1.shape == img.shape and out1.dtype == np.float32, kind
        assert 0.0 <= out1.min() and out1.max() <= 1.0, kind
        assert np.array_equal(out1, out2) and p1 == p2, kind
        assert ops.psnr(img, out1) < 60, f"{kind} did not change the image"


def test_severity_monotonic():
    img, light, depth = _image()
    assets = _assets(light, depth)
    for kind in TYPES:
        if kind in PRESENCE_ONLY:
            continue
        means = []
        for b in (1, 2, 3):
            vals = [ops.psnr(img, ops.render(img, (kind,), {kind: b}, np.random.default_rng(s), CFG, assets)[0])
                    for s in range(6)]
            means.append(float(np.mean(vals)))
        assert means[0] > means[1] > means[2], f"{kind} input PSNR not decreasing: {means}"


def test_mosaic_matches_dcpt():
    path = Path("/csehome/p26cs0003/krish/projects/dcpt/basicsr/utils/mosaic_util.py")
    if not path.is_file():
        return
    spec = importlib.util.spec_from_file_location("dcpt_mosaic", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    img, _, _ = _image()
    img = img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2]   # DCPT helper needs even sizes (it runs on crops)
    u8 = ops.to_uint8(img)
    reference = cv2.cvtColor(module.mosaic_CFA_Bayer(u8)[0], cv2.COLOR_BAYER_BG2BGR_EA).astype(np.float32) / 255.0
    assert np.array_equal(ops.op_mosaic(img), reference)


def test_jpeg_matches_cv2_bgr_path():
    img, _, _ = _image()
    bgr = cv2.cvtColor(ops.to_uint8(img), cv2.COLOR_RGB2BGR)
    dec = cv2.imdecode(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 20])[1], cv2.IMREAD_COLOR)
    reference = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    assert np.array_equal(ops.op_jpeg(img, 20), reference)


def test_low_haze_match_onerestore():
    path = Path("/csehome/p26cs0003/krish/projects/OneRestore/syn_data/syn_data.py")
    if not path.is_file():
        return
    src = path.read_text().split('if __name__ == "__main__":')[0].replace("from skimage import exposure", "")
    namespace = {}
    exec(compile(src, str(path), "exec"), namespace)
    img, light, depth = _image()
    ref_low = namespace["syn_low"](img.astype(np.float64), light.astype(np.float64), ops._gray(img).astype(np.float64),
                                   light_max=2.4, light_min=2.4, noise_max=0.0, noise_min=0.0)
    assert np.abs(ops.op_low(img, light, 2.4) - ref_low).max() < 2e-3
    depth3 = np.repeat(depth[:, :, None], 3, axis=2)              # OneRestore reads depth as 3-channel
    ref_haze = namespace["syn_haze"](img, depth3, beta_max=1.3, beta_min=1.3, A_max=0.8, A_min=0.8)
    assert np.abs(ops.op_haze(img, depth, 1.3, 0.8) - ref_haze).max() < 1e-5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
