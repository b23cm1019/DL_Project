"""Spatially varying severity fields for Stream B (Stage 2 "field" replay, 2026-12-30).

A field sample is a Stream B scene re-rendered on a window with the severity of one or two of its spatial
types varying across the image: the type's severity parameter becomes a per-pixel map
    p(x) = p0 + m(x) (p1 - p0)
with m(x) in [0, 1] a random mask (mask families below), p0 / p1 drawn inside two severity bins (or the
type's identity value for bin 0, so the type fades out). Every other type keeps the record's stored
parameters and stays uniform.

Per-type physics (same formulas as sev10d.ops):
  low   gamma(x) in op_low's darkening guide^gamma (bin 0: gamma = 1, no darkening)
  haze  beta(x) in t = exp(-d beta(x)) (non-homogeneous haze; airlight A constant)
  rain  level(x) -> density(x) (streak-seed probability) and opacity(x); the number of layers is an integer
        and stays at the heavier end's value; bin 0 fades the opacity to zero with the mask
  snow  no continuous severity (bins = Snow100K mask categories S / M / L): the snow layer is the blend
        M(x) = (1 - m) M_bin0 + m M_bin1 of one mask per category (bin 0: no mask)

Mask families are chosen to differ from the analyzer test sets: E2 / E3 masks are a thresholded smooth random
field plus a linear trend (cdd_composites.soft_mask) and E3f fields are a ramp plus 1-3 Gaussian bumps
(cdd_severity_sets.smooth_field). Neither is used here.
  soft_shape      1-3 ellipses / rotated rectangles, feathered 2-48 px
  soft_halfplane  a half-plane through the patch at a random angle, feathered 8-96 px (a partial ramp)
  radial          a disc around a centre that may lie outside the patch, feathered 16-96 px (light source,
                  vignette, local fog)
  hard_step       a rectangle or half-plane with a hard edge (window frame, rain behind glass, shadow)
"""
import numpy as np

from . import ops
from .types import RENDER_ORDER

FIELD_TYPES = ("low", "haze", "rain", "snow")
FAMILIES = ("soft_shape", "soft_halfplane", "radial", "hard_step")
FAMILY_PROB = (0.35, 0.25, 0.20, 0.20)


# ----------------------------------------------------------------------------- masks
def _feather(signed, width):
    """signed distance (px, > 0 inside) -> [0, 1]; ~12 % to ~88 % across `width` px; width 0 = hard edge."""
    if width <= 0:
        return (signed > 0).astype(np.float32)
    return (1.0 / (1.0 + np.exp(np.clip(-4.0 * signed / width, -60.0, 60.0)))).astype(np.float32)


def sample_mask(h, w, rng, crop=128, family=None):
    """Mask [h, w] in [0, 1] for a render window of h x w; shapes are sized relative to a `crop` x `crop`
    training crop so the variation is visible inside one crop. Returns (mask, family)."""
    if family is None:
        family = FAMILIES[int(rng.choice(len(FAMILIES), p=FAMILY_PROB))]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h / 2.0, w / 2.0
    half = crop / 2.0

    def centre():
        return cy + rng.uniform(-half, half), cx + rng.uniform(-half, half)

    if family in ("soft_shape", "hard_step") and (family == "soft_shape" or rng.random() < 0.5):
        width = 0.0 if family == "hard_step" else float(rng.uniform(2, 48))
        n = 1 if family == "hard_step" else int(rng.integers(1, 4))
        m = np.zeros((h, w), np.float32)
        for _ in range(n):
            area = rng.uniform(0.15, 0.6) * crop * crop / n
            aspect = np.exp(rng.uniform(-np.log(2.5), np.log(2.5)))
            a, b = np.sqrt(area * aspect / np.pi), np.sqrt(area / aspect / np.pi)   # semi-axes, px
            y0, x0 = centre()
            th = rng.uniform(0, np.pi)
            u = (xx - x0) * np.cos(th) + (yy - y0) * np.sin(th)
            v = -(xx - x0) * np.sin(th) + (yy - y0) * np.cos(th)
            if rng.random() < 0.5:                                   # ellipse
                signed = (1.0 - np.sqrt((u / a) ** 2 + (v / b) ** 2)) * min(a, b)
            else:                                                    # rotated rectangle, same area
                ra, rb = a * np.sqrt(np.pi) / 2.0, b * np.sqrt(np.pi) / 2.0
                signed = -np.maximum(np.abs(u) - ra, np.abs(v) - rb)
            m = np.maximum(m, _feather(signed, width))
        return m, family
    # half-plane (soft_halfplane, or the other half of hard_step)
    width = 0.0 if family == "hard_step" else float(rng.uniform(8, 96))
    if family == "radial":
        width = float(rng.uniform(16, 96))
        y0, x0 = cy + rng.uniform(-1.5, 1.5) * half, cx + rng.uniform(-1.5, 1.5) * half
        r0 = rng.uniform(0.35, 1.2) * crop
        return _feather(r0 - np.sqrt((yy - y0) ** 2 + (xx - x0) ** 2), width), family
    y0, x0 = centre()
    th = rng.uniform(0, 2 * np.pi)
    return _feather((xx - x0) * np.cos(th) + (yy - y0) * np.sin(th), width), family


# ----------------------------------------------------------------------------- field operators
def _field(m, p0, p1):
    return (p0 + m * (p1 - p0)).astype(np.float32)


def op_low_field(img, light, gamma):
    """op_low with a per-pixel gamma [h, w]; returns (image, visible strength)."""
    guide = np.clip(ops._guided(light, ops._gray(img)), 1e-4, 1.0)
    out = np.clip(img / (guide[:, :, None] + 1e-7) * ((guide + 1e-7) ** gamma)[:, :, None], 0, 1)
    return out, 1.0 - (guide + 1e-7) ** (gamma - 1.0)


def op_haze_field(img, depth, beta, A):
    d = np.minimum(1.0 - ops.cv2.blur(depth, (22, 22)), 0.7)
    t = np.exp(-d * beta)
    return np.clip(img * t[:, :, None] + A * (1.0 - t[:, :, None]), 0, 1), 1.0 - t


def op_rain_field(img, rng, density, opacity, layers, angle, length, width):
    """op_rain with per-pixel density and opacity [h, w]; returns (image, visible layer)."""
    h, w = img.shape[:2]
    rain = np.zeros((h, w), np.float32)
    for _ in range(layers):
        layer_len = max(5, int(round(length * rng.uniform(0.8, 1.2))))
        layer = ops.rain_layer(h, w, density / layers, layer_len, angle + rng.uniform(-5, 5), width, rng)
        rain = 1.0 - (1.0 - rain) * (1.0 - layer)
    vis = np.clip(opacity * rain, 0, 1)
    return np.clip(img + vis[:, :, None], 0, 1), vis


INTERIOR = 0.2      # field endpoints are drawn from the middle 60 % of a bin's range, so adjacent bins stay apart

_SEVERITY_KEY = {"low": "gamma", "haze": "beta", "rain": "level"}


def _endpoint(kind, b, rng, cfg):
    p = ops.sample_params(kind, b, rng, cfg)
    key = _SEVERITY_KEY.get(kind)
    if key is not None:
        lo, hi = cfg["types"][kind]["bins"][int(b)][key]
        p[key] = float(lo + (hi - lo) * rng.uniform(INTERIOR, 1.0 - INTERIOR))
    return p


def field_params(kind, b0, b1, stored, rng, cfg):
    """Endpoint parameters for bins b0 / b1 (0 = type absent). Nuisance parameters (haze A, rain angle /
    length / width) come from the record's stored parameters so only severity changes."""
    p = {}
    for end, b in (("p0", b0), ("p1", b1)):
        p[end] = _endpoint(kind, b, rng, cfg) if b > 0 else None
    if kind == "haze":
        A = stored.get("A") if stored else None
        p["A"] = float(A) if A is not None else float(rng.uniform(*cfg["types"]["haze"]["nuisance"]["A"]))
    if kind == "rain":
        src = stored or next(v for v in (p["p0"], p["p1"]) if v is not None)
        p.update({k: src[k] for k in ("angle", "length", "width")})
    return p


def render_field(clean, assets, active, stored_params, base_bins, spec, rng, cfg):
    """Render `active` in RENDER_ORDER on a window; `spec` = {type: {"b0", "b1", "mask" [h, w]}} for the
    field types, every other type uses its stored parameters (re-drawn noise / streaks / snow mask).
    Returns (image, visible-strength maps {spatial type: [h, w]}) with ops.render's occlusion rule."""
    out = clean.astype(np.float32, copy=True)
    maps = {}
    for kind in RENDER_ORDER:
        if kind not in active:
            continue
        before = out
        if kind in spec:
            f = spec[kind]
            m, b0, b1 = f["mask"], f["b0"], f["b1"]
            pr = field_params(kind, b0, b1, stored_params.get(kind), rng, cfg)
            if kind == "low":
                g0 = pr["p0"]["gamma"] if pr["p0"] else 1.0
                g1 = pr["p1"]["gamma"] if pr["p1"] else 1.0
                out, s = op_low_field(out, assets["light"], _field(m, g0, g1))
            elif kind == "haze":
                be0 = pr["p0"]["beta"] if pr["p0"] else 0.0
                be1 = pr["p1"]["beta"] if pr["p1"] else 0.0
                out, s = op_haze_field(out, assets["depth"], _field(m, be0, be1), pr["A"])
            elif kind == "rain":
                lm = cfg["types"]["rain"]["level_map"]
                l0 = pr["p0"]["level"] if pr["p0"] else None
                l1 = pr["p1"]["level"] if pr["p1"] else None
                if l0 is not None and l1 is not None:
                    lev = _field(m, l0, l1)
                    dens = 10 ** (np.log10(lm["density"][0]) + (np.log10(lm["density"][1]) - np.log10(lm["density"][0])) * lev)
                    opac = lm["opacity"][0] + (lm["opacity"][1] - lm["opacity"][0]) * lev
                    layers = ops.rain_from_level(max(l0, l1), lm)["layers"]
                else:                                               # fade to zero: opacity follows the mask
                    lv = l1 if l1 is not None else l0
                    w = m if l1 is not None else 1.0 - m
                    q = ops.rain_from_level(lv, lm)
                    dens, opac, layers = np.full_like(m, q["density"]), q["opacity"] * w, q["layers"]
                out, s = op_rain_field(out, rng, dens.astype(np.float32), opac.astype(np.float32), layers,
                                       pr["angle"], pr["length"], pr["width"])
            elif kind == "snow":
                h, w = out.shape[:2]
                M0 = assets["snow_mask"](pr["p0"]["category"], h, w, rng)[0] if pr["p0"] else np.zeros((h, w), np.float32)
                M1 = assets["snow_mask"](pr["p1"]["category"], h, w, rng)[0] if pr["p1"] else np.zeros((h, w), np.float32)
                M0 = M0 if M0.ndim == 2 else M0.mean(axis=2)
                M1 = M1 if M1.ndim == 2 else M1.mean(axis=2)
                s = np.clip((1.0 - m) * M0 + m * M1, 0, 1).astype(np.float32)
                out = ops.op_snow(out, s)
            else:
                raise KeyError(kind)
            out = out.astype(np.float32, copy=False)
        else:
            params = dict(stored_params[kind]) if stored_params.get(kind) is not None else \
                ops.sample_params(kind, base_bins[kind], rng, cfg)
            aux = {}
            out = ops.apply(kind, out, params, rng, assets, aux).astype(np.float32, copy=False)
            s = ops._strength(kind, before, params, assets, aux)
        if s is not None and kind in ops.SPATIAL_TYPES:
            keep = 1.0 - s
            if kind in ("haze", "snow", "inpaint"):
                for k in maps:
                    maps[k] = maps[k] * keep
            maps[kind] = np.clip(s, 0, 1).astype(np.float32)
    return out, maps
