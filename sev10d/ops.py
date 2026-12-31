"""Sev10D degradation operators. Images are float32 RGB in [0, 1], shape HxWx3.

References:
  low, haze        OneRestore syn_data.py (guided-filter Retinex darkening; depth scattering model); v2 `model: raw`
                   low light = linear-light exposure field + colour cast + Poisson-Gaussian noise (LOL-v1-like)
  rain             procedural streaks (noise seeds -> rotated line kernel -> blur), MiOIR/UniRestorer family
  snow             Snow100K masks: img * (1 - M) + M
  noise            AWGN on the 0-255 scale (DCPT/Restormer convention), clipped
  motion           random-trajectory blur kernel (Boracchi & Foi style); v2 `model: camera` = non-uniform camera
                   shake (sub-frame averaging in linear light, translation + rotation + depth parallax)
  defocus          anti-aliased disk (pillbox) kernel
  jpeg             cv2 JPEG encode/decode
  mosaic           DCPT: RGGB CFA sampling + cv2.COLOR_BAYER_BG2BGR_EA (copied exactly)
  inpaint          DCPT polylines, density matched per 128x128 area
All randomness flows through the caller's numpy Generator, so a render is reproducible from its seed.
"""
import cv2
import numpy as np

from .types import RENDER_ORDER


# ----------------------------------------------------------------------------- parameters
def _uniform(rng, bounds):
    return float(rng.uniform(bounds[0], bounds[1]))


def _int_inclusive(rng, bounds):
    return int(rng.integers(int(bounds[0]), int(bounds[1]) + 1))


def rain_from_level(level, level_map):
    d0, d1 = np.log10(level_map["density"][0]), np.log10(level_map["density"][1])
    o0, o1 = level_map["opacity"]
    l0, l1 = level_map["layers"]
    return {"density": float(10 ** (d0 + (d1 - d0) * level)), "opacity": float(o0 + (o1 - o0) * level),
            "layers": int(round(l0 + (l1 - l0) * level))}


def _log_uniform(rng, bounds):
    return float(np.exp(rng.uniform(np.log(bounds[0]), np.log(bounds[1]))))


def sample_params(kind, severity_bin, rng, cfg):
    spec = cfg["types"][kind]
    b = spec["bins"][int(severity_bin)]
    nu = spec.get("nuisance", {})
    if kind == "low" and spec.get("model") == "raw":
        cast = np.exp(rng.uniform(-nu["cast_log"], nu["cast_log"], 3))
        return {"model": "raw", "stops": _uniform(rng, b["stops"]), "field_log_ratio": _uniform(rng, nu["field_log_ratio"]),
                "field_seed": int(rng.integers(0, 2 ** 31 - 1)), "cast": [float(c) for c in cast / np.exp(np.log(cast).mean())],
                "shot": _log_uniform(rng, nu["shot"]), "read": _log_uniform(rng, nu["read"])}
    if kind == "motion" and spec.get("model") == "camera":
        return {"model": "camera", "length": _uniform(rng, b["length"]), "curvature": _uniform(rng, nu["curvature"]),
                "rot_share": _uniform(rng, nu["rot_share"]), "parallax": _uniform(rng, nu["parallax"]),
                "traj_seed": int(rng.integers(0, 2 ** 31 - 1)), "map_norm": float(spec["map_norm"])}
    if kind == "low":
        return {"gamma": _uniform(rng, b["gamma"])}
    if kind == "haze":
        return {"beta": _uniform(rng, b["beta"]), "A": _uniform(rng, nu["A"])}
    if kind == "rain":
        widths = [w for w in range(int(nu["width"][0]), int(nu["width"][1]) + 1) if w % 2 == 1]
        level = _uniform(rng, b["level"])
        return {"level": level, **rain_from_level(level, spec["level_map"]), "angle": _uniform(rng, nu["angle"]),
                "length": _int_inclusive(rng, nu["length"]), "width": int(rng.choice(widths))}
    if kind == "snow":
        return {"category": b["category"]}
    if kind == "noise":
        return {"sigma": _uniform(rng, b["sigma"])}
    if kind == "motion":
        return {"length": _int_inclusive(rng, b["length"]), "curvature": _uniform(rng, nu["curvature"])}
    if kind == "defocus":
        return {"radius": _uniform(rng, b["radius"])}
    if kind == "jpeg":
        return {"quality": _int_inclusive(rng, b["quality"])}
    if kind == "mosaic":
        return {}
    if kind == "inpaint":
        return {"lines_per_patch": _int_inclusive(rng, b["lines_per_patch"]),
                "thickness": _int_inclusive(rng, nu["thickness"]), "color": str(rng.choice(["white", "black"]))}
    raise KeyError(kind)


# ----------------------------------------------------------------------------- helpers
def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _guided(guide, image, window=(3, 3), eps=0.01):
    mean_i, mean_p = cv2.blur(guide, window), cv2.blur(image, window)
    var = cv2.blur(guide * guide, window) - mean_i * mean_i
    cov = cv2.blur(guide * image, window) - mean_i * mean_p
    a = cov / (var + eps)
    return cv2.blur(a, window) * guide + cv2.blur(mean_p - a * mean_i, window)


def _filter(img, kernel):
    return cv2.filter2D(img, -1, kernel.astype(np.float32), borderType=cv2.BORDER_REFLECT)


def to_uint8(img):
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- operators
def op_low(img, light, gamma):
    guide = np.clip(_guided(light, _gray(img)), 1e-4, 1.0)[:, :, None]
    return np.clip(img / (guide + 1e-7) * (guide + 1e-7) ** gamma, 0, 1)


def op_haze(img, depth, beta, A):
    t = np.exp(-np.minimum(1.0 - cv2.blur(depth, (22, 22)), 0.7) * beta)[:, :, None]
    return np.clip(img * t + A * (1.0 - t), 0, 1)


def rain_layer(h, w, density, length, angle, width, rng):
    seeds = (rng.random((h, w)) < density).astype(np.float32) * rng.uniform(0.6, 1.0, (h, w)).astype(np.float32)
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    centre = ((length - 1) / 2.0, (length - 1) / 2.0)
    kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D(centre, 90.0 + angle, 1.0), (length, length))
    if width > 1:
        kernel = cv2.GaussianBlur(kernel, (width, width), 0)
    kernel /= kernel.sum() + 1e-8
    streak = _filter(seeds, kernel) * length          # restore per-streak brightness
    return np.clip(cv2.GaussianBlur(streak, (3, 3), 0.5), 0, 1)


def op_rain(img, rng, density, opacity, layers, angle, length, width, aux=None):
    h, w = img.shape[:2]
    rain = np.zeros((h, w), np.float32)
    for _ in range(layers):
        layer_len = max(5, int(round(length * rng.uniform(0.8, 1.2))))
        layer = rain_layer(h, w, density / layers, layer_len, angle + rng.uniform(-5, 5), width, rng)
        rain = 1.0 - (1.0 - rain) * (1.0 - layer)       # screen-combine layers
    if aux is not None:
        aux["rain"] = np.clip(opacity * rain, 0, 1)
    return np.clip(img + opacity * rain[:, :, None], 0, 1)


def op_snow(img, mask):
    m = mask if mask.ndim == 3 else mask[:, :, None]
    return np.clip(img * (1.0 - m) + m, 0, 1)


def op_noise(img, rng, sigma):
    return np.clip(img + rng.normal(0.0, sigma / 255.0, img.shape).astype(np.float32), 0, 1)


def motion_kernel(length, curvature, rng, steps=96):
    direction = np.exp(1j * rng.uniform(0, 2 * np.pi))
    points = [0j]
    for _ in range(steps):
        direction *= np.exp(1j * rng.normal(0.0, curvature / np.sqrt(steps / 16)))
        points.append(points[-1] + direction)
    traj = np.asarray(points)
    traj -= (traj.real.min() + traj.real.max()) / 2 + 1j * (traj.imag.min() + traj.imag.max()) / 2
    span = max(np.ptp(traj.real), np.ptp(traj.imag), 1e-6)
    traj *= (length - 1) / span
    size = length + 2 + (length + 1) % 2                 # odd, with a 1-px margin
    c = (size - 1) / 2.0
    kernel = np.zeros((size, size), np.float32)
    fine = np.interp(np.linspace(0, len(traj) - 1, len(traj) * 8), np.arange(len(traj)), traj.real) + 1j * \
        np.interp(np.linspace(0, len(traj) - 1, len(traj) * 8), np.arange(len(traj)), traj.imag)
    for p in fine:                                        # bilinear splatting
        x, y = p.real + c, p.imag + c
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        dx, dy = x - x0, y - y0
        for xx, yy, wgt in ((x0, y0, (1 - dx) * (1 - dy)), (x0 + 1, y0, dx * (1 - dy)),
                            (x0, y0 + 1, (1 - dx) * dy), (x0 + 1, y0 + 1, dx * dy)):
            if 0 <= xx < size and 0 <= yy < size:
                kernel[yy, xx] += wgt
    return kernel / kernel.sum()


def op_motion(img, rng, length, curvature):
    return np.clip(_filter(img, motion_kernel(length, curvature, rng)), 0, 1)


def disk_kernel(radius, supersample=8):
    r = int(np.ceil(radius))
    size = 2 * r + 1
    coords = (np.arange(size * supersample) + 0.5) / supersample - (size / 2.0)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    inside = (xx ** 2 + yy ** 2 <= radius ** 2).astype(np.float32)
    kernel = inside.reshape(size, supersample, size, supersample).mean(axis=(1, 3))
    return kernel / kernel.sum()


def op_defocus(img, radius):
    return np.clip(_filter(img, disk_kernel(radius)), 0, 1)


# ----------------------------------------------------------------------------- v2 operators (3D / 5D rebuild)
# Opt-in through `model:` in the bins YAML (low: raw, motion: camera); without it every operator above is unchanged,
# so the v1 corpus still re-renders pixel-identically.
LIN_GAMMA = 2.2           # display gamma used to linearise / re-encode (GoPro's own CRF approximation)
LOW_STOPS_MAX = 10.0      # low-light map strength = stops of darkening / 10 (k = 2^-10 -> 1)


def smooth_field(h, w, seed):
    """Deterministic smooth field in [-1, 1]: a random linear ramp plus 1-2 broad Gaussian bumps of random sign."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    diag = float(np.hypot(h, w))
    a = g.uniform(0, 2 * np.pi)
    f = g.uniform(0.0, 1.0) * ((xx - w / 2) * np.cos(a) + (yy - h / 2) * np.sin(a)) / diag
    for _ in range(int(g.integers(1, 3))):
        cy, cx = g.uniform(-0.1, 1.1) * h, g.uniform(-0.1, 1.1) * w
        r = g.uniform(0.25, 0.7) * diag
        f = f + g.choice([-1.0, 1.0]) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
    lo, hi = float(f.min()), float(f.max())
    return (2.0 * (f - lo) / max(hi - lo, 1e-6) - 1.0).astype(np.float32)


def low_exposure(h, w, params):
    """Per-pixel exposure k(x) = 2^-stops * g(x) / median(g), g = exp(field_log_ratio / 2 * field): the median pixel
    gets exactly 2^-stops and the brightest / darkest regions differ by up to exp(field_log_ratio)."""
    g = np.exp(0.5 * params["field_log_ratio"] * smooth_field(h, w, params["field_seed"]))
    return np.clip(2.0 ** -params["stops"] * g / float(np.median(g)), 2.0 ** -LOW_STOPS_MAX, 1.0).astype(np.float32)


def op_low_raw(img, rng, params):
    """Low light in linear light (LOL-v1-like): linearise, scale by a spatially varying exposure k(x), per-channel
    cast, Poisson-Gaussian sensor noise var = shot * y + read (Brooks et al. CVPR'19 form), re-encode."""
    h, w = img.shape[:2]
    y = np.power(np.clip(img, 0, 1), LIN_GAMMA) * low_exposure(h, w, params)[:, :, None]
    y = y * np.asarray(params["cast"], np.float32)[None, None, :]
    std = np.sqrt(params["shot"] * np.clip(y, 0, 1) + params["read"]).astype(np.float32)
    y = y + rng.standard_normal(y.shape).astype(np.float32) * std
    return np.power(np.clip(y, 0, 1), 1.0 / LIN_GAMMA).astype(np.float32)


def _camera_steps(length):
    return int(np.clip(np.ceil(length / 1.5) + 1, 9, 33))


def camera_path(h, w, params, depth=None):
    """Per-sub-frame displacement fields of a shaken camera, relative to the middle sub-frame (the sharp GT, as in
    GoPro): translation along a random curved path scaled per pixel by depth parallax, plus in-plane rotation about
    a point near the centre (Whyte et al. IJCV'12 non-uniform blur). Scaled so the MEDIAN per-pixel path length
    equals params['length']. Yields (dx, dy) per sub-frame and the path-length map (pixels)."""
    g = np.random.default_rng(params["traj_seed"])
    n = _camera_steps(params["length"])
    direction, pts = np.exp(1j * g.uniform(0, 2 * np.pi)), [0j]
    for _ in range(n - 1):
        direction *= np.exp(1j * g.normal(0.0, params["curvature"] / np.sqrt(n / 16)))
        pts.append(pts[-1] + direction)
    trans = np.asarray(pts)
    trans_len = max(float(np.abs(np.diff(trans)).sum()), 1e-6)
    theta = np.cumsum(np.r_[0.0, g.normal(0.0, 1.0, n - 1) + g.choice([-1.0, 1.0]) * 0.8])
    theta_len = max(float(np.abs(np.diff(theta)).sum()), 1e-6)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h / 2 + g.uniform(-0.2, 0.2) * h, w / 2 + g.uniform(-0.2, 0.2) * w
    ry, rx = yy - cy, xx - cx
    half_diag = 0.5 * float(np.hypot(h, w))
    scale = np.ones((h, w), np.float32)
    if depth is not None and params["parallax"] > 0:          # near (bright inverse depth) moves more
        d = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        scale = np.clip(1.0 + params["parallax"] * (d - float(d.mean())) * 2.0, 0.2, None)
    share = params["rot_share"]
    t_unit = (1.0 - share) / trans_len                         # translation path length 1 - share (unscaled)
    a_unit = share / (theta_len * 0.5)                         # rotation path at half the half-diagonal = share
    a_unit /= half_diag

    def disp(i, s):
        t = (trans[i] - trans[n // 2]) * t_unit * s
        a = (theta[i] - theta[n // 2]) * a_unit * s
        c, si = np.cos(a), np.sin(a)
        return (t.real * scale + (c - 1) * rx - si * ry, t.imag * scale + si * rx + (c - 1) * ry)

    def path_len(s):
        total, prev = np.zeros((h, w), np.float32), disp(0, s)
        for i in range(1, n):
            cur = disp(i, s)
            total += np.hypot(cur[0] - prev[0], cur[1] - prev[1])
            prev = cur
        return total

    s = params["length"] / max(float(np.median(path_len(1.0))), 1e-6)
    s *= params["length"] / max(float(np.median(path_len(s))), 1e-6)      # one correction for the rotation's nonlinearity
    return [disp(i, s) for i in range(n)], path_len(s)


def op_motion_camera(img, params, depth=None):
    """Average of the image warped along the camera path, in linear light (GoPro frame averaging)."""
    h, w = img.shape[:2]
    lin = np.power(np.clip(img, 0, 1), LIN_GAMMA).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    steps, _ = camera_path(h, w, params, depth)
    acc = np.zeros_like(lin)
    for dx, dy in steps:
        acc += cv2.remap(lin, (xx + dx).astype(np.float32), (yy + dy).astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)
    return np.power(np.clip(acc / len(steps), 0, 1), 1.0 / LIN_GAMMA).astype(np.float32)


def op_jpeg(img, quality):
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(to_uint8(img), cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def mosaic_cfa_bayer(rgb_uint8):
    """Copied from DCPT basicsr/utils/mosaic_util.py::mosaic_CFA_Bayer (returns CFA only)."""
    h, w = rgb_uint8.shape[:2]
    masks = []
    for (y, x) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        m = np.zeros((h, w), bool)
        m[y::2, x::2] = True
        masks.append(m)
    r_m, g_m, b_m = masks[0], masks[1] | masks[2], masks[3]     # RGGB
    mask = np.stack([r_m, g_m, b_m], axis=-1)
    return np.multiply(mask, rgb_uint8).sum(2).astype(np.uint8)


def op_mosaic(img):
    cfa = mosaic_cfa_bayer(to_uint8(img))
    return cv2.cvtColor(cfa, cv2.COLOR_BAYER_BG2BGR_EA).astype(np.float32) / 255.0   # DCPT keeps this as RGB


def op_inpaint(img, rng, lines_per_patch, thickness, color, aux=None):
    h, w = img.shape[:2]
    total = max(1, int(round(lines_per_patch * h * w / (128.0 * 128.0))))
    mask = np.zeros((h, w, 3), np.uint8)
    for _ in range(total):
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x2 = int(np.clip(x1 + rng.integers(-128, 129), 0, w - 1))
        y2 = int(np.clip(y1 + rng.integers(-128, 129), 0, h - 1))
        mask = cv2.polylines(mask, [np.array([[x1, y1], [x2, y2]], np.int32).reshape(-1, 1, 2)], False,
                             (1, 1, 1), int(thickness))
    mask = mask.astype(np.float32)
    if aux is not None:
        aux["inpaint"] = mask[:, :, 0].copy()
    return np.clip(img + mask, 0, 1) if color == "white" else np.clip(img - mask, 0, 1)


# ----------------------------------------------------------------------------- composition
def apply(kind, img, params, rng, assets, aux=None):
    """`aux` (optional dict) receives the operator's spatial layer (rain / snow / inpaint) for dense maps;
    passing it never changes the random stream or the output."""
    if kind == "low" and params.get("model") == "raw":
        return op_low_raw(img, rng, params)
    if kind == "motion" and params.get("model") == "camera":
        return op_motion_camera(img, params, assets.get("depth"))
    if kind == "low":
        return op_low(img, assets["light"], params["gamma"])
    if kind == "haze":
        return op_haze(img, assets["depth"], params["beta"], params["A"])
    if kind == "rain":
        return op_rain(img, rng, **{k: params[k] for k in ("density", "opacity", "layers", "angle", "length", "width")},
                       aux=aux)
    if kind == "snow":
        mask, mask_id = assets["snow_mask"](params["category"], img.shape[0], img.shape[1], rng)
        params["mask_id"] = mask_id
        if aux is not None:
            aux["snow"] = (mask if mask.ndim == 2 else mask.mean(axis=2)).astype(np.float32)
        return op_snow(img, mask)
    if kind == "noise":
        return op_noise(img, rng, params["sigma"])
    if kind == "motion":
        return op_motion(img, rng, params["length"], params["curvature"])
    if kind == "defocus":
        return op_defocus(img, params["radius"])
    if kind == "jpeg":
        return op_jpeg(img, params["quality"])
    if kind == "mosaic":
        return op_mosaic(img)
    if kind == "inpaint":
        return op_inpaint(img, rng, params["lines_per_patch"], params["thickness"], params["color"], aux=aux)
    raise KeyError(kind)


# ----------------------------------------------------------------------------- dense strength maps
# Types whose visible strength varies over the image get a stored map; the others (noise, motion,
# defocus, jpeg, mosaic) are spatially uniform in this synthesis and are rebuilt from the bins.
SPATIAL_TYPES = ("low", "haze", "rain", "snow", "inpaint")
MAP_CELL = 8                                         # one map cell = 8x8 image pixels (= the H/8 feature grid)
_MAP_POOL = {"low": "mean", "haze": "mean", "rain": "max", "snow": "max", "inpaint": "max", "motion": "mean"}


def spatial_types(cfg=None):
    """Map channels of a corpus: the v1 five, plus motion when the bins use the spatially varying camera model."""
    if cfg is not None and cfg["types"].get("motion", {}).get("model") == "camera":
        return SPATIAL_TYPES + ("motion",)
    return SPATIAL_TYPES


def _strength(kind, before, params, assets, aux):
    """Per-pixel visible strength in [0, 1] of the operator just applied, or None if uniform."""
    if kind == "low" and params.get("model") == "raw":     # stops of darkening / 10 (colour cast ignored)
        k = low_exposure(before.shape[0], before.shape[1], params)
        return np.clip(np.log2(1.0 / k) / LOW_STOPS_MAX, 0, 1).astype(np.float32)
    if kind == "motion" and params.get("model") == "camera":    # per-pixel blur path length / map_norm
        _, length = camera_path(before.shape[0], before.shape[1], params, assets.get("depth"))
        return np.clip(length / params["map_norm"], 0, 1).astype(np.float32)
    if kind == "low":                                 # darkening factor of op_low: 1 - guide^(gamma-1)
        guide = np.clip(_guided(assets["light"], _gray(before)), 1e-4, 1.0)
        return 1.0 - (guide + 1e-7) ** (params["gamma"] - 1.0)
    if kind == "haze":
        return 1.0 - np.exp(-np.minimum(1.0 - cv2.blur(assets["depth"], (22, 22)), 0.7) * params["beta"])
    if kind in ("rain", "snow", "inpaint"):
        return aux[kind]
    return None


def pool_map(strength, mode):
    """HxW strength -> ceil(H/8) x ceil(W/8) cells (edge-padded); cell (i, j) covers pixels [8i, 8i+8)."""
    h, w = strength.shape
    ph, pw = (-h) % MAP_CELL, (-w) % MAP_CELL
    s = np.pad(strength, ((0, ph), (0, pw)), mode="edge")
    s = s.reshape(s.shape[0] // MAP_CELL, MAP_CELL, s.shape[1] // MAP_CELL, MAP_CELL)
    return s.max(axis=(1, 3)) if mode == "max" else s.mean(axis=(1, 3))


def render(clean, active, bins, rng, cfg, assets, return_maps=False):
    """Apply `active` degradations in RENDER_ORDER (or the bins' `render_order`, v2: rain, snow, haze, motion,
    defocus, low, mosaic, noise, jpeg, inpaint = scene, then blur during the exposure, then exposure and sensor noise
    on all incoming light). `bins` maps type -> severity bin (1..3).

    return_maps=True also returns {type: HxW visible strength} for the active SPATIAL_TYPES.
    "Visible" means later occluders attenuate earlier layers: haze multiplies earlier maps by its
    transmission t, snow by (1 - mask), inpainting by (1 - mask). The image and the random stream are
    identical with or without maps.
    """
    out = clean.astype(np.float32, copy=True)
    params, maps = {}, {}
    for kind in cfg.get("render_order") or RENDER_ORDER:        # v2 bins: camera order (scene -> blur -> exposure)
        if kind in active:
            params[kind] = sample_params(kind, bins.get(kind, 1), rng, cfg)
            aux = {} if return_maps else None
            before = out
            out = apply(kind, out, params[kind], rng, assets, aux).astype(np.float32, copy=False)
            if return_maps:
                s = _strength(kind, before, params[kind], assets, aux)
                if s is not None:
                    keep = 1.0 - s                    # visibility left for earlier layers
                    if kind in ("haze", "snow", "inpaint"):
                        for k in maps:
                            maps[k] = maps[k] * keep
                    maps[kind] = np.clip(s, 0, 1).astype(np.float32)
    return (out, params, maps) if return_maps else (out, params)


def cell_maps(maps, shape, channels=SPATIAL_TYPES):
    """{type: HxW} -> uint8 [len(channels), ceil(H/8), ceil(W/8)]; absent types are zero."""
    h, w = shape[:2]
    out = np.zeros((len(channels), -(-h // MAP_CELL), -(-w // MAP_CELL)), np.uint8)
    for i, kind in enumerate(channels):
        if kind in maps:
            out[i] = np.clip(np.round(pool_map(maps[kind], _MAP_POOL[kind]) * 255.0), 0, 255).astype(np.uint8)
    return out


def psnr(a, b):
    mse = float(np.mean((np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2))
    return 99.0 if mse <= 1e-12 else 10.0 * np.log10(1.0 / mse)
