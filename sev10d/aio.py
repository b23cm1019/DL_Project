"""Standard 3D / 5D all-in-one benchmarks (AirNet / PromptIR / AdaIR protocol): the parts shared by the manifest
builder, Stage 2, the Stage 3 cache, Stage 3 and the evaluator.

A manifest row is {id, setting, type, dataset, lq_path, gt_path, online_op, active_degradations, repeat, ...}.
Denoising rows have lq_path null and online_op {"sigma_choice": [sigma]}: the noisy image is made from the clean one.
  training          fresh noise on every crop (AdaIR single_degrade)
  cache / val / test the row's own fixed draw (noise_seed), so a full image is reproducible
The Stage 3 cache holds the analyzer's output for that one fixed draw per (image, sigma). This is safe with fresh
training noise: over 32 images x 3 sigmas, a second draw changed the analyzer's probabilities by 0.002-0.004 on
average, versus 0.05-0.06 between neighbouring sigmas (measured 2026-12-21, CutMix Stage 2 analyzer).
"""
import random
import zlib

import numpy as np

BASE = 16     # AirNet / PromptIR / AdaIR centre-crop every test image to a multiple of 16


def add_noise(image, sigma, seed=None):
    """AWGN as in AirNet / PromptIR / AdaIR: uint8 clean + randn * sigma, clipped to [0, 255], truncated to uint8.

    image: HxWx3 float in [0, 1]. seed None = numpy's global generator (training workers); else a fixed draw."""
    clean = np.round(np.clip(image, 0, 1) * 255.0)
    normal = np.random.randn if seed is None else np.random.RandomState(seed).randn
    noisy = np.clip(clean + normal(*clean.shape) * sigma, 0, 255).astype(np.uint8)
    return noisy.astype(np.float32) / 255.0


def is_online(row):
    """True for rows whose degraded image is generated from the clean one (denoising)."""
    return row.get("lq_path") is None


def sigma_of(row):
    return random.choice(row["online_op"]["sigma_choice"])


def seed_of(row):
    return int(row.get("noise_seed", zlib.crc32(str(row["id"]).encode())))


def center_crop_base(image, base=BASE):
    """PromptIR / AdaIR crop_img: centre crop of an HxWxC image so both sides are multiples of `base`."""
    h, w = image.shape[:2]
    dh, dw = h % base, w % base
    return image[dh // 2:h - dh + dh // 2, dw // 2:w - dw + dw // 2]
