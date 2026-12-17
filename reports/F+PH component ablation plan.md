# F+PH component ablations: what each component adds, and where to measure it

Written 2026-12-17.

**Base model B = Arm F+PH.** It is V3-new plus two additions:
- the local phase-aware high-band FFT loss (Arm F);
- illumination and SNR maps (Arm PH).

**Rule for every arm:**
- Copy the F+PH config with exactly ONE change.
- Use the same initialisation (EncTap Stage 2 `net_g`), seed, data, losses, and 750k cosine schedule, stopped at **100k**.
- Pair each arm per image against **B at 100k**.
- Evaluate every arm on the same **core suite**, plus the **probe suite of its component**. The probe suite is where the component is expected to matter; CDD-11 alone cannot show what most components do.

## 1. The arms

| # | Component | Arm (one change vs B) | Training needed | Status |
|---|---|---|---|---|
| — | base | **B** = F+PH | 100k | B1 job (Blackwell, ≤ Dec 18 20:07) or new server; its 100k checkpoint is the anchor |
| 1a | severity estimation: any conditioning | **S-none**: `condition_mode: none`. Restorer from Stage 2, no analyzer signal. L/SNR maps stay on (PH FiLM is applied regardless) | Stage 3, 100k | new |
| 1b | … type only, global | **S-type-vec**: type-only collapse + no map | Stage 3, 100k | new (optional, completes the 2×2) |
| 1c | … type + severity, global | **S-sev-vec**: no map (`drop_map`) | Stage 3, 100k | new |
| 1d | … type only, dense | **S-type-map**: type-only collapse, map kept | Stage 3, 100k | new |
| 1e | … type + severity, dense | = **B** | — | base |
| 2 | crop size | **C-128**: `gt_size: 128`, batch 64 (same pixels per update as 256 × 16, so only the *context* changes) | Stage 3, 100k | new |
| 3 | local phase / region FFT | **F-off** = Arm PH (exists, 100k) | — | **exists** |
| 4a | CutMix in the restorer (Stage 3) | **X-s3off**: `cutmix_prob: 0`, CutMix analyzer kept | Stage 3, 100k | new |
| 4b | CutMix in the analyzer (Stage 2) | **X-s2off**: old (non-CutMix) analyzer and its cache, Stage 3 CutMix kept | Stage 3, 100k (old cache exists, no Stage 2 replay) | new |
| 5 | illumination / SNR maps | **PH-off** = Arm F (exists, 100k) | — | **exists** |
| — | both F and PH off | V3-new (exists, 100k) | — | **exists**: gives the F × PH 2×2 for free |

**Notes on the severity family (1a–1e):**
- It is a 2×2 {type-only, type + severity} × {global vector, + dense map}, plus "none".
- How to read it:
  - none → type: the value of knowing *which* degradation;
  - type → severity: the value of knowing *how strong*;
  - vector → map: the value of knowing *where*;
  - the 2×2 interaction: whether severity pays mainly *through* the map.
- If one run must go, drop 1b.

**Training cost:**
- 6 new runs (7 with 1b), each 100k.
- About 25 h on a Blackwell at 8×2, about 1.3 days on an A100 (assumed).
- With 2 Blackwells + the new server, all six fit in about 3 days.

**Already-made configs:**
- The A0/A1/A2 configs (`restormer_ablation_a*`) are on the **F** recipe. They correspond to 1a / 1d / 1c without PH.
- For this table I re-base them on F+PH and add 1b, C-128, X-s3off and X-s2off.
- If A0–A2 are already running on the new server, keep them. They pair with F 100k and show the same thing one level down, so they are still usable for a "with or without PH" robustness check.

## 2. Core suite (every arm)

| Eval | Set | Flags / metric | What it gives |
|---|---|---|---|
| C1 | CDD-11 test, all 2,200 | `--error_bands --brightness_bands` | standard table: 11 settings + single / double / triple means, frequency split of the remaining error, dark / mid / bright thirds |
| C2 | same-scene composites (exists: `datasets/CDD11/test_composite`, 10 pairs × 100 scenes) | `--regions` | PSNR inside region A, region B and the boundary band, where the degradation changes inside one image |
| C3 | clean pass-through (new manifest: CDD-11 clean images as input, 200) | PSNR(output, input) | "do no harm": does the model change images that need nothing? |

## 3. Probe suite per component

### 1. Severity estimation (1a–1e)

| Probe | Set | Metric | Expected if the component works |
|---|---|---|---|
| **P-sweep** | **severity sweep** (to build): 50 CDD-11 test scenes × {low, haze, rain, snow} × 5 levels, 2 of them beyond the training range | PSNR vs level per type; analyzer predicted bin vs true level (Spearman ρ) | **Type-only and none:** fixed restoration strength, so they over-restore mild levels and under-restore heavy ones. **Severity arms:** track the level; the gap grows at the extremes. This is the most direct test of severity |
| **P-2sev** | **same-type, two-severity composites** (to build): one image, light haze in region A and heavy haze in region B (same for low, rain, snow), GT unchanged | region PSNR, A and B separately | Only **1e (B)** can restore the two regions differently. 1c (severity, no map) must pick one strength; 1d (map, no severity) knows *where* but not *how much*. This isolates the dense **severity** map, which no other paper can test |
| P-comp | C2 (types differ between regions) | region PSNR, map vs vector | 1d/1e above 1b/1c: the map localises the type |
| P-unseen | unseen combinations (to build): R+S, L+R+S, H+R+S, L+H+R+S | PSNR | Severity + map generalise compositionally |
| P-clean | C3 | PSNR(out, in) | Conditioned arms leave clean images nearly unchanged; S-none may "restore" them |
| P-test (free, on B only) | C1 + C2 | `--type_only`, `--map_mode flat / shuffle / none`, `--constant_condition` | The trained B *uses* severity and map content (a causal test) |

### 2. Crop size (C-128 vs B)

| Probe | Set | Metric | Expected |
|---|---|---|---|
| P-tone | C1 | `error_bands`: DC + low-band error share; per setting | 256 lowers the *low-frequency* (global tone / veil) error. Strongest on haze and low-light, which need image-scale context |
| P-real | real haze (exists: Dense / NH / O-HAZE) + SOTS-outdoor (exists) | PSNR, DC share | Wider context gives better global tone on large non-uniform haze |
| P-context (optional tool) | C1 | tiled inference at 128 / 256 / full with the map cropped per tile (needs `--tile` to support `--map`) | How much each model *depends* on context. C-128 should lose less from tiling, B more |

### 3. Local phase-aware, region-aware FFT (F-off = PH vs B)

| Probe | Set | Metric | Expected |
|---|---|---|---|
| P-band | C1, low and low+X settings | `error_bands`: high-band (< 8 px) error share and MSE | The F term lowers the high-band error, which is 61–79 % of the low-light error |
| P-phase (new metric) | C1 | **local amplitude vs phase error** in the high band (32-px Hann tiles: |A_out − A_gt| vs the remaining complex error) | F lowers the *phase* part (texture or noise in the wrong place), which the global amplitude loss cannot see |
| P-dark-noise | C1 | `brightness_bands`: `mse_high_dark` | Less high-frequency noise in the darkest third |
| P-texture | C1 + Rain100L/H, CSD (exist) | gradient-domain PSNR (edges); LPIPS if installed (`pip install lpips` is not available yet) | Sharper, correctly placed detail |

### 4. CutMix (X-s3off, X-s2off vs B)

| Probe | Set | Metric | Expected |
|---|---|---|---|
| P-loc (analyzer, no training) | C2 composites | `scripts/sev10d/cdd_composites.py check`: presence AUC on the side that has the type vs the side that does not. Already measured: old vs CutMix analyzer, low AUC 0.51 → 0.999, haze \| low_haze 0.76 → 0.996, rain beside snow 0.75 → 0.97 | Stage 2 CutMix teaches the **analyzer** to localise. This is the table for 4b's analyzer claim |
| P-region | C2 + P-2sev | region PSNR, especially the **boundary band** | X-s3off: worse at boundaries (the restorer never saw a degradation edge). X-s2off: worse where the old analyzer could not localise (low-light pairs) |
| P-mapuse | C2 | map gain = full − `--map_mode flat`, per arm | CutMix *increases how much the restorer uses the map*. Without CutMix the map gain is ~0 (S1 measured +0.14 on composites, V-family more) |
| C1 | CDD-11 | average | Expected **≈ 0**: CDD-11 training images are spatially uniform. State this explicitly so a flat CDD-11 number is not read as failure |

### 5. Illumination and SNR maps (PH-off = F vs B)

| Probe | Set | Metric | Expected |
|---|---|---|---|
| P-illum | C1, low and low+X | **illumination curve** (new: 10 deciles of the input's local illumination, PSNR and high-band error per decile; extends `--brightness_bands`) | Gain grows toward the darkest deciles |
| P-subcell | C2 `clear|low`, `low|low_haze` | boundary band split **< 8 px** vs 8–32 px from the mask edge (new split of `--regions`) | The severity map is 8-px cells; the PH maps are full resolution. PH should win inside the first 8 px of an illumination edge |
| P-layout (free, on B) | C1 + C2 | `--photo_mode flat` vs full | The per-pixel layout matters, not just the image-mean brightness |
| P-real-low | LOL-v1 (15) / LOL-v2-real (100): **not on disk**, small download | PSNR, dark-noise high-band | Real dark noise is spatially varying. Appendix, because of the domain gap |

## 4. What has to be built

| Item | Effort | Uses |
|---|---|---|
| **Severity sweep set** (P-sweep) | CPU script with the Sev10D renderers in `sev10d/ops.py` (`op_low`, `op_rain`, `op_snow`, `op_haze`) on 50 CDD-11 test clean scenes. Low, rain and snow are direct; **haze needs a depth map per scene**. Check `prepare_assets.py` for the depth step; if it is not available, sweep haze with CDD-11-like uniform β and say so. Also writes the ground-truth level per image | P-sweep, the analyzer ρ |
| **Two-severity composites** (P-2sev) | Extend `cdd_composites.py build`: the same soft masks, but A / B = the same type at two sweep levels | P-2sev, P-region |
| **Unseen combinations** | Same renderers, 4 combinations × 50 scenes | P-unseen |
| **Clean pass-through manifest** | Trivial: lq = gt = clean | C3 |
| `--illum_curve` | Small eval flag (deciles instead of thirds) | P-illum |
| `--regions` boundary split < 8 / 8–32 px | Small eval change | P-subcell, P-region |
| `--freq_detail` (local amplitude vs phase error) | Small eval flag (same tiles as the F loss) | P-phase |
| Gradient-domain PSNR | Small | P-texture |
| *(optional)* `--tile` with `--map` | Medium (crop the map cells per tile, aligned to 8 px) | P-context |
| *(optional)* LOL download, `lpips` install | Download | P-real-low, P-texture |

**Disk:** /scratch is at about 278 of 300 GB. The new sets total about 3,000 images (~2–3 GB). Keep them at 50 scenes.

## 5. Running order and GPU plan

1. **B (F+PH) to 100k first.** Every comparison pairs against it.
   - B1 starts it on Blackwell GPU 1 by Dec 18 20:07 and continues to 500k as the main run. Its 100k checkpoint is ready about a day later.
   - If F+PH also runs on the new server, use whichever reaches 100k first as the anchor, and the same run for 500k.
2. **Arms on whichever GPUs are free**, priority 1a, 1d, 1c, 4b, 4a, 2, then 1b.
   - **B2 needs a decision.** Its current plan extends Arm **F** to 750k. If F+PH is the final method, that extension adds a model we will not report. **Recommendation:** change B2's plan to evaluate F at 500k, then run ablation arms (two 100k arms, about 2 days). Extend **F+PH** 500k → 750k after B1 reaches 500k (about Dec 23; +2.3 days).
3. **Evaluation:** core + probe suite, about 6,000 images per arm, about 10 h on an A6000 (less on a Blackwell or A100). Run on the new server, or inside the Blackwell jobs with `srun --overlap`, which does not count against the job limit.
4. **Free probes on B at 100k as soon as it exists:** P-test, P-layout, P-mapuse.

**Calendar:**

| Date | Milestone |
|---|---|
| ~Dec 19–20 | B at 100k |
| ~Dec 23 | arms done |
| ~Dec 24–25 | suites evaluated |
| Dec 31 | numbers frozen |

## 6. How the paper table reads

| Component | Row: vs B (paired Δ, CDD-11 avg) | Where it shows (component-specific column) |
|---|---|---|
| Severity: none / type / +severity / +map | 1a, 1b, 1c, 1d | P-sweep slope / extremes; P-2sev region PSNR; P-clean |
| Crop 256 vs 128 | 2 | low-frequency error share; real haze DC |
| Local phase FFT | 3 | high-band error share; phase-error part; dark-third noise |
| CutMix: restorer / analyzer | 4a, 4b | boundary-band PSNR; map gain (full − flat); analyzer localisation AUC |
| L / SNR maps | 5 | darkest-decile PSNR; < 8 px boundary PSNR |

Each row then says *what* the component adds, not only *how much*. Every number is paired over the same images, with a bootstrap 95% CI. Sets with fewer than about 100 images (LOL-v1) go to the appendix.
