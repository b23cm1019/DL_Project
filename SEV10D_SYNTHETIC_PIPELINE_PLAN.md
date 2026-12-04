# Sev10D: Synthetic Degradation Pipeline — Implementation Plan

Status: **implemented; corpus build running** (2026-12-01). See "Implementation record" below for
what changed relative to the original plan.

## Implementation record (2026-12-01)

**Code map**

| Piece | File |
|---|---|
| Type universe, mixes, render order | `sev10d/types.py` |
| 10 operators + composition | `sev10d/ops.py` (tests: `tests/test_sev10d_ops.py`, 6/6 pass, incl. exact DCPT mosaic/JPEG and OneRestore low/haze match) |
| Pack storage | `sev10d/pack.py` |
| Asset loading, snow-mask bank | `sev10d/assets.py` |
| Download spec / fetcher | `options/sev10d/sources_v1.yml`, `scripts/sev10d/fetch_sources.py` |
| Inventory / screening / routing / freeze | `scripts/sev10d/{build_inventory,screen_sources,route_sources,freeze_sources}.py` |
| Assets / calibration / plan / render / finalize | `scripts/sev10d/{prepare_assets,calibrate_bins,build_plan,render_plan,finalize_render}.py` |
| Stream A manifest | `scripts/sev10d/build_real_manifests.py` |
| Training | `basicsr/data/sev10d_dataset.py` (`Sev10DDataset`), `StreamMixedBatchSampler` (data_sampler.py, `sampler_type: stream_mixed`), label masks + `presence_only_types` in `severity_aware_dcpt_model.py` (backward compatible) |
| Configs | `options/sev10d/stage1_nafnet.yml`, `options/sev10d/stage2_cdd_nafnet.yml` |
| Jobs | `slurm/sev10d/{fetch,sources,route_assets,calibrate_plan,render}.sh` |

**Changes vs. the plan**
- **Mirrors.** Every source comes from Hugging Face mirrors with the standard Restormer/NAFNet layouts
  (`laoduanaaa/Image_Restoration_Datasets`, `Anbinh93/image_restoration` for Snow100K train,
  `geekyrakshit/LoL-Dataset`, `desonglll/reside-SOTS`, `dronefreak/CSD`, `fancongyi/snow100k` for test2000).
  The OTS subset was extracted selectively from the 47 GB split zip (11.7 GB read).
  It is the AirNet/PromptIR list (72,135 = 2,061 x 35, identical in both repos), which matches DCPT's count.
- **Snow masks** are recovered from Snow100K training pairs (x = y(1-z) + z), because the official
  Drive release stalled. Recomposition MAE vs the synthetic images is 0.002-0.010.
  Masks come from training scenes not used in Stream B and are binned S/M/L by coverage tercile.
- **Storage = packs.** /scratch is local to the login node and NFS on compute nodes
  (measured ~7 creates/s and ~20 opens/s per process, but 132 MB/s streaming). Stream B images and
  assets are therefore stored in append-only packs referenced by [pack, offset, nbytes].
- **Calibration is content-matched.** Each knob is swept on the benchmark's own train GTs:
  GoPro, DPDD, Rain13K, and OTS scenes with their own depth.
- **Rain** uses one knob `level` that maps to density, opacity and layers.
- **Leakage found in the standard training sets** (exact NCC >= 0.99): OTS -> SOTS-outdoor 63,
  BSD400 -> Rain100L/H 134, Rain13K -> CBSD68 68, Snow100K train -> Snow100K test 23
  (plus 43 near-exact, 0.97-0.99). Zero exact CDD-11 matches.
  All flagged images, including about 800 layout false positives, are dropped from BOTH streams.
- **Stage 3** (Plan B cached-condition pipeline, 4-type calibrator) is not yet ported to 10 types. Supersedes the 4-primitive
`severity_cdd11_lsdir_outdoor_v1` corpus for new experiments. That corpus is
kept as-is because the ablation suite and published Stage 1/2 checkpoints
depend on it.

---

## 0. Fixed design decisions (agreed)

| Topic | Decision |
|---|---|
| Degradation universe | DCPT 10D: low, haze, rain, snow, noise, motion blur, defocus blur, JPEG, mosaic, inpainting |
| Mixable vs single-only | 8 mixable; **mosaic and inpainting are single-only** |
| Exclusions | at most one of {rain, snow}; at most one of {motion, defocus} |
| k (degradations per image) | k_max = 5; share k1 20%, k2 30%, k3 25%, k4 15%, k5 10%; 141 valid mixes, each balanced exactly |
| Severity cap | for k >= 4, at most two types at bin 3 |
| Severity bins | 0 absent, 1/2/3 mild/medium/severe; one severity parameter per type, everything else is a nuisance parameter independent of the bin; edges anchored to the benchmarks and checked by calibration (section 5) |
| Clean pool | **standard restoration datasets only** (the ones DCPT/UniRestorer train on); no LSDIR, no CDD-11 (train or test) |
| Pool policy | Policy B: high-quality (HQ) scenes take any eligible mix; web-JPEG weather scenes take weather-only and weather + noise/blur mixes, **never JPEG**, and their "JPEG absent" / "noise absent" labels are masked as unknown |
| Working resolution | long side = min(native, 720 px); **never upscale** |
| Stream B size | 100k train + 6k val renders; renders per scene about 6 (outdoor HQ), 6 (indoor HQ), 3 (web) |
| Stage 1 data | 50% Stream A (real 10D pairs, type labels) + 50% Stream B (synthetic, severity labels) per batch |
| Leakage rules | no CDD-11 before Stage 2; every validation set carved from a train split; final checkpoint of a fixed schedule; perceptual dedupe of the whole pool against every test set |
| Render order | low → rain → snow → haze → blur → [Bayer CFA → noise → demosaic] → JPEG; inpainting only as a single |

---

## 1. Storage budget (quota-bound)

Personal `/scratch` quota is **300 GB** (203 GB used on 2026-12-01). The cleanup
in `SPACE_CLEANUP` (section 13) frees about 85-90 GB, leaving about 185 GB.

| Item | Estimate |
|---|---|
| Raw standard datasets: DIV2K, Flickr2K, BSD400, WED, GoPro, DPDD, OTS subset, Rain13K, Snow100K train + masks, LOLv1, LOLBlur | ~45-55 GB (verify per download) |
| Test sets (CBSD68, Kodak24, Urban100, LIVE1, Rain100L/H, SOTS-out, Snow100K-L, CSD test, GoPro/DPDD/LOL/LOLBlur test) | ~8-12 GB |
| Assets: 720 px clean copies, depth, illumination maps for ~24k scenes | ~12 GB |
| Stream B: 106k PNG at about 720 px | ~70 GB |
| **Total new** | **~140-150 GB** (fits after cleanup; no room for a second full corpus version) |

All new data lives under one versioned root, never overwritten:

```
/scratch/p26cs0003/krish/datasets/standard/<dataset>/...   raw downloads
/scratch/p26cs0003/krish/sev10d_v1/
  sources/      audit, dedupe, leakage, routing, split, sources_v1.jsonl
  assets/       clean/, depth_map/, light_map/, snow_mask/{S,M,L}/, asset_provenance.json
  calibration/  benchmark_stats.json, sweep/, calibration_report.md, severity_bins_v1.yml
  plans/        train.jsonl, val.jsonl, summary.json, audit.json
  data/         images/{train,val}/, manifests/{train,val}.jsonl, reports/render_audit.json
  real/         Stream A manifests per dataset + streamA_train.jsonl
```

---

## 2. Phase 1: Acquire datasets

One CPU Slurm wrapper per dataset group under `slurm/sev10d/download_*.sh` (no
node pin; the user submits jobs). Each job writes a `download_report.json` with
file counts and fails if the expected count is not reached.

| Dataset | Part needed | Use | Expected count (verify) |
|---|---|---|---|
| DIV2K | train HR | clean pool (HQ) + Stream A noise/JPEG/mosaic/inpaint | 800 |
| Flickr2K | HR | clean pool (HQ) + Stream A | 2,650 |
| BSD400 | train | clean pool (HQ) + Stream A | 400 |
| WED | all | clean pool (HQ) + Stream A | 4,744 |
| GoPro (GOPRO_Large) | train blur/sharp; test | Stream A motion; HQ pool (sharp, subsampled); test | 2,103 train / 1,111 test |
| DPDD | train/test, `inputC` + `target` | Stream A defocus; HQ pool; test | ~350 train / 76 test |
| RESIDE-β OTS | DCPT's 2,061-scene subset (72,135 hazy) | Stream A haze; web pool | 2,061 clean |
| Rain13K | train input/target | Stream A rain; web pool | 13,712 pairs |
| Snow100K | train (gt, synthetic, mask); test-L | Stream A snow; web pool; snow masks; test | 50,000 train |
| LOLv1 | train 485 / eval 15 | Stream A low-light; HQ pool (normal); test | 485 / 15 |
| LOLBlur | train/test | mixed benchmark (Stage 2/3 protocol) | per release |
| Test-only sets | CBSD68, Kodak24, Urban100, LIVE1, Rain100L, Rain100H, SOTS-outdoor, CSD test | evaluation + leakage screening | — |

**OTS subset source.** DCPT's config points at `OTS_BETA/original` with 2,061 scenes
× 35. AirNet and PromptIR publish an OTS list (`hazy_outside.txt`, 72,135
entries) that appears to be the same subset. Verify this against DCPT's count
before freezing.

---

## 3. Phase 2: Source preparation (`scripts/sev10d/`)

### 3.1 `audit_sources.py`
Generalised from `scripts/audit_lsdir_hr.py` (no hard-coded 84,991). For each
dataset: fully decode every image, record `dataset, split, source_relpath,
width, height, format, pixel_sha256`, and fail on any decode error.
Output: `sources/audit_<dataset>.jsonl`.

### 3.2 `dedupe_sources.py`: internal duplicates
- Exact duplicates by `pixel_sha256`.
- Near duplicates by 64-bit dHash plus 32×32 normalised-thumbnail correlation (NCC), the same two signals used in the 2026-11-30 CDD audit.
- **GoPro:** keep every 10th sharp frame per video (2,103 → about 210).
- **Rain14000 inside Rain13K:** keep one target per clean scene (14 variants → 1).
- Output: `sources/dedupe_report.json` plus the kept list.

### 3.3 `screen_test_leakage.py`: test-set exclusion
Compare every kept clean image against every test set and against **all CDD-11
images (train + test)**.
- Flag a pair when dHash distance <= 8 or NCC >= 0.93.
- Build contact sheets for visual review of flagged pairs.
- Drop every confirmed match.
- Known risk spots to check explicitly:
  - SOTS-outdoor vs OTS
  - Rain100L/H vs BSD400 and Rain1800 (all derived from BSDS)
  - CBSD68 vs BSD400
  - CDD-11 clear vs OTS, Snow100K and Rain13K

Output: `sources/leakage_report.json` (pair list, decision, reviewer note).

### 3.4 `assign_quality_tier.py`
- **HQ:** DIV2K, Flickr2K, BSD400 (standard clean convention), WED, GoPro-subsampled, DPDD, LOL-normal.
- **Web:** OTS, Rain13K targets, Snow100K gt.
- LOL-normal is dim and noisy: low-light is ineligible and the noise label is unknown.
- GoPro: motion blur is ineligible.

### 3.5 Scene routing
Generalise `scripts/route_lsdir_sources_clip.py`: remove the fixed record count
and accept multiple manifests. Same OpenCLIP ViT-B/32 prompts: `outdoor_weather`,
`natural_lowlight` (natural indoor/night), `reject`.
- Review contact sheets with `scripts/render_lsdir_routing_contact_sheets.py`.
- Snow100K: keep `outdoor_weather` only, then a seeded sample of 10,000.
- `reject` images are dropped from Stream B (they stay in Stream A, which is DCPT's data as-is).

### 3.6 `freeze_sources.py`
- Source-disjoint split, about 92/8 (≈22k train / 2k val scenes), stratified by dataset and tier.
- Writes `sources_v1.jsonl` with one record per scene: `scene_id, dataset, tier, route, split, eligible_types[], label_mask{type: known|unknown}`.
- Writes a sha256 of the ordered list into `sources/summary.json`.
- Refuses to overwrite.

**Eligibility rules:**

| Scene type | Allowed |
|---|---|
| outdoor HQ | everything |
| indoor/natural HQ | no haze/rain/snow |
| web (outdoor) | low, haze, rain, snow, noise, motion, defocus; **no JPEG, mosaic, inpainting** |
| LOL-normal | no low-light |
| GoPro | no motion |

---

## 4. Phase 3: Assets (`scripts/sev10d/prepare_assets.py`, GPU job)

Adapted from `scripts/prepare_lsdir_severity_assets.py`:
- **Working copy:** long side min(native, 720), INTER_AREA downscale only, lossless PNG.
- **Depth:** MiDaS **DPT_Large** (stronger than the old MiDaS_small; MegaDepth is not available), min-max normalised, near = bright, matching the haze operator's `1 - depth` convention.
- **Illumination:** max-RGB + Gaussian σ=3, the LIME initial estimate, as before; logged as a stand-in for LIME/RetinexFormer.
- **Snow masks:** copy the Snow100K mask set into `snow_mask/{S,M,L}`. If the training masks carry no S/M/L label, bin them by coverage-fraction terciles and record that in provenance.
- **No rain, motion-kernel or defocus assets:** these are generated procedurally from the per-render seed.
- Writes `asset_provenance.json` (models, versions, policies) and refuses to overwrite.

---

## 5. Phase 4: Operator library and severity table

### 5.1 Single source of truth
- `basicsr/utils/degradation_types.py`: `TYPES` (10, fixed order), `MIXABLE`, `SINGLE_ONLY`, `EXCLUSIVE_PAIRS`, `RENDER_ORDER`. Every script and model imports from here, replacing the scattered `TYPES = ("low","haze","rain","snow")` constants.
- `basicsr/data/sev10d_ops.py`: one function per operator, `op(img, severity_value, nuisance, rng, assets) -> img` (float32 RGB in [0,1]), plus `sample_params(type, bin, rng)`.
- `options/sev10d/severity_bins_v1.yml`: the bin table **as data**, so calibration edits a YAML file, not code.

### 5.2 Operators and starting bin edges (pixel sizes at the 720 px working scale)

| Type | Operator (reference) | Severity parameter: bins 1 / 2 / 3 | Nuisance (independent of bin) |
|---|---|---|---|
| low | OneRestore Retinex: `img / I * I^γ`, **no internal noise** (UniRestorer convention) | γ 1.5-2.0 / 2.0-2.5 / 2.5-3.0 | — |
| haze | atmospheric scattering, `t = exp(-β·min(1 - blur22(depth), 0.7))` (OneRestore) | β 0.75-1.15 / 1.15-1.7 / 1.7-2.4 | A ~ U[0.6, 1.0] |
| rain | procedural streaks: sparse noise → motion-blur kernel (length, angle) → opacity; 1-3 layers (MiOIR/UniRestorer family) | density × opacity: Rain100L-like (1 layer, opacity 0.3-0.5) / medium (0.5-0.7) / Rain100H-like (2-3 layers, 0.7-0.9) | angle ±30°, length 15-40 px, width 1-3 px |
| snow | `img·(1 - M) + M` with Snow100K masks (CDD, UniRestorer) | mask category S / M / L | which mask, flip, random crop |
| noise | AWGN on the 0-255 scale, clipped | σ 10-20 / 20-35 / 35-55 | — |
| motion | random-trajectory kernel (Boracchi & Foi; as used in DeblurGAN) | length 9-17 / 17-27 / 27-41 px | trajectory shape, direction |
| defocus | disk (pillbox) kernel | radius 2-4 / 4-7 / 7-11 px | — |
| JPEG | cv2 `IMWRITE_JPEG_QUALITY` | q 35-50 / 20-35 / 10-20 | — |
| mosaic | DCPT `mosaic_CFA_Bayer` + cv2 `BAYER_BG2BGR_EA` | presence only (ordinal loss masked) | — |
| inpainting | DCPT polylines (5-10 strokes, 5-10 px, white/black) | masked-area fraction, split into terciles of the DCPT generator range | positions, colour |

**Sensor chain when mosaic or noise is active.** The sensor stage runs as Bayer
CFA sampling → noise → demosaic. Mosaic is single-only, so in mixes this
reduces to "noise".

### 5.3 Unit tests (`tests/test_sev10d_ops.py`)
- dtype, shape and range [0,1]; deterministic for a fixed seed.
- **Monotonic severity:** mean input PSNR strictly decreases from bin 1 to bin 3 for every type with an ordinal scale.
- **Reference equality** against code copied from DCPT (noise, JPEG, mosaic, inpainting) and OneRestore (low and haze formulas) on fixed inputs.
- Order invariants: JPEG is the last pixel operation; mosaic and inpainting never appear in a mix.

---

## 6. Phase 5: Calibration gate (`scripts/sev10d/calibrate_bins.py`)

This uses **benchmark train splits only**, so it introduces no leakage.

1. **Measure benchmark statistics:** input-PSNR(LQ, GT) distributions on Rain100L train, Rain100H/RainTrainH train, GoPro train, DPDD train, LOLv1 train, Snow100K train and OTS (by β). Noise and JPEG are analytic, so they need no measurement.
2. **Sweep:** render 200 singles per type × bin on HQ **val** scenes.
3. **Rule:** the benchmark median falls in bin 2, and its P10-P90 range lies inside bins 1-3.
4. **Adjust** only the bins that fail.
5. **Freeze:** write `calibration/severity_bins_v1.yml` (copied into `options/sev10d/`), `calibration_report.md` with histograms and contact sheets per type × bin, and record its sha256 in the plan summary.

**Go/no-go:** no render plan is built until every ordinal type passes, or a
documented exception is accepted.

---

## 7. Phase 6: Render plan (`scripts/sev10d/build_plan.py`)

Generalises `scripts/build_lsdir_cdd11_render_plan.py`.
- **Inputs:** `sources_v1.jsonl`, `severity_bins_v1.yml`, k shares, totals (100,000 / 6,000), seed.
- **Mixes:** enumerate the 141; split the train and val totals across mixes by k share, so every mix gets an exact count.
- **Assignment** (most-constrained-first greedy, seeded tie-breaks):
  1. weather + JPEG mixes → outdoor HQ only
  2. weather + noise/blur → outdoor HQ or web
  3. weather-only → any outdoor
  4. no-weather → any HQ
  - Each scene's renders get **distinct mixes**.
  - Caps: at most 8 renders per HQ scene and at most 4 per web scene. These are sanity caps; the expected values are about 6 and 3.
- **Severity:**
  - k <= 3: cycle through all 3^k joint states uniformly (shuffled).
  - k >= 4: draw bins independently, with the severe cap applied.
  - mosaic: no bin.
- **Row schema:** `plan_id, split, scene_id, dataset, tier, composition, active_degradations (render order), severity_bins[10], label_mask[10], render_seed, relative_output_path`.
- **Audit** (`plans/audit.json`, hard failure on any violation):
  - exact per-mix counts
  - per-type marginals
  - k histogram
  - zero eligibility violations
  - zero train/val scene overlap
  - zero CDD-11 or test-set sources
  - renders-per-scene distribution per pool

---

## 8. Phase 7: Render and finalise

- `scripts/sev10d/render_plan.py`: sharded, resumable CPU renderer (pattern from `scripts/render_lsdir_cdd11_plan.py`).
  - Atomic `.partial` writes.
  - Each record stores sampled parameters plus proxies: final input PSNR and per-type isolated input PSNR.
  - Slurm: 16 processes in one CPU job.
  - Expected time is about 2× the old 512 px render per image; measure with a 1,000-image pilot shard first.
- `scripts/sev10d/finalize_render.py` (pattern from `finalize_lsdir_cdd11_render.py`):
  - verifies every plan row exists, decodes every image, and re-checks scene disjointness;
  - writes `data/manifests/{train,val}.jsonl`, `reports/render_audit.json` and a dataset card (`DATASET_CARD.md`: sources, counts, operators, bins, licences).

---

## 9. Phase 8: Stream A (real paired) manifests

`scripts/sev10d/build_real_manifests.py` writes one manifest per dataset:
`{lq_path | online_op, gt_path, dataset, active_degradations:[type], label_mask, has_severity:false}`.

- **Real paired:** GoPro, DPDD, OTS (2,061 × 35), Rain13K, Snow100K, LOLv1.
- **Online (DCPT recipe, unchanged):** noise σ∈[1,50], JPEG q∈{10,20,30,40,50}, mosaic, inpainting on DFWB.
  - These keep **type-only** labels, so Stream A stays identical to DCPT's pre-training data.
  - Severity supervision comes only from Stream B.
- **Sampling:** uniform over the 10 types, replacing DCPT's enlarge ratios. This gives the same effect (about equal exposure per type) and makes it explicit.

---

## 10. Phase 9: Framework code changes

| File | Change |
|---|---|
| `basicsr/utils/degradation_types.py` (new) | single source of truth for types, order, rules |
| `basicsr/data/severity_dcpt_dataset.py` | 10 types; per-type `label_mask`; new `source: real10d` (Stream A incl. DCPT online ops, ported from `dcpt/basicsr/data/paired_image_dataset.py`) and `source: sev10d` (Stream B) |
| `basicsr/models/severity_aware_dcpt_model.py` | `_per_type_balanced_type_loss` and `_per_type_ordinal_severity_loss` take a `[B,10]` known-mask; presence-only types skip the ordinal term |
| `basicsr/data/data_sampler.py` + `basicsr/severity_train.py` | new `stream_mixed` batch sampler: fixed A/B split per batch; A uniform over types; B composition-balanced (reuse `CompositionBalancedSampler` grouping) |
| `basicsr/archs/feature_severity_extractor_arch.py` | `num_types: 10` (40 logits) via config only |
| `basicsr/archs/severity_conditioned_full_{nafnet,restormer}_arch.py` | condition dim 40 via config; check calibrator init for 10 types |
| CDD-11 manifests | add `label_mask`: low/haze/rain/snow known; the other 6 types unknown |
| Scripts with local `TYPES` (`validate_*`, `cache_*`, `severity_full_analysis.py`, eval) | import from `degradation_types.py` |
| `options/sev10d/` (new) | stage1 (A+B), stage2_cdd (CDD train + B replay), stage3_cdd; later stage2/3 for LOLBlur and 5D |
| In-house DCPT baseline | DCPT pre-training on Stream A only (10-class focal loss, their recipe), then the same CDD fine-tune; this is the matched baseline next to the reported numbers |

Tests: dataset smoke tests (shapes, masks), loss with all-unknown masks returns
0 without NaN, sampler A/B ratio exact per batch, and a 500-iteration GPU smoke
run per stage.

---

## 11. Phase 10: Stage protocols and validation (no leakage)

| Stage | Train data | Validation (monitoring only) | Checkpoint |
|---|---|---|---|
| 1 | Stream A + Stream B (50/50) | Stream B val (6k, held-out scenes) | final, 100k |
| 2 (CDD) | CDD-11 train (946 scenes) + Stream B replay | CDD val (237 train-carved scenes) + B val | final, 50k |
| 3 (CDD) | CDD-11 train, all 13,013 pairs (parity with DCPT/UniRestorer) | 237-scene subset (sanity only, inside the train set); **never the test set** | final, 750k |
| Test | CDD-11 test (2,200), evaluated once at the end | — | — |

The same pattern applies to LOLBlur and to the 5D/7T/10D single-degradation
protocols, each with its official train split. CDD-11 is never seen before
Stage 2. Replace the Plan B `val_subset.jsonl` (220 CDD test images) in all
future Stage 3 configs.

---

## 12. Job sequence (the user submits; QoS: 2 running / 3 submitted)

| # | Job | Resource | Depends on |
|---|---|---|---|
| 0 | Space cleanup (after approval) | login | — |
| 1 | Downloads (2-3 grouped jobs) | CPU | 0 |
| 2 | audit + dedupe + leakage screen | CPU | 1 |
| 3 | CLIP routing + contact-sheet review | 1 GPU | 2 |
| 4 | freeze sources | CPU (minutes) | 3 + review |
| 5 | assets (DPT_Large depth) | 1 GPU | 4 |
| 6 | operator unit tests + calibration sweep | CPU | 5 |
| 7 | build plan + audit | CPU (minutes) | 6 gate |
| 8 | render pilot shard → full render (16 proc) | CPU | 7 |
| 9 | finalise + Stream A manifests | CPU | 8 |
| 10 | 500-iteration smoke runs per stage | 1-2 GPU | 9 + code |
| 11 | in-house DCPT baseline pretrain + Stage 1 → 2 → 3 | GPU | 10 |

Code work (phases 4, 9 and 10) proceeds in parallel with jobs 1-5.

---

## 13. SPACE_CLEANUP (proposed; nothing deleted without approval)

Audit of 2026-12-01: no running jobs. Keep everything referenced by current
configs, evals or the ablation suite.

| Item | Size | Reason it is safe |
|---|---|---|
| `experiments/DCPT_NAFNet_Synthetic_Pretrain_100k` (keep `*.log`, `*.yml`) | ~14 GB | superseded run on deleted `stage0_synthetic`; no config references it |
| Old `training_states/*.state` except the newest per run (10 runs) | ~39 GB | resume files; the newest one per run is kept for resuming |
| Intermediate `models/net_*_<iter>.pth`, keeping latest, final, and the 500k/700k/750k/350k/50k checkpoints that evals or configs use | ~33 GB | not referenced anywhere |
| `datasets/HQ50K_subset10k_v1` | 0.95 GB | cancelled provisional download (per docs) |
| `envs/hq50k_img2dataset_py310`, `envs/lsdir_hf_transfer_py310` | 0.8 GB | download-only environments for retired datasets |
| `smokes/final_train_45337`, `sevdcpt/ablations_smoke` | 1.6 GB | finished smoke outputs |
| **Total** | **~88 GB** (superseded by the exact list below: **81.3 GB**) | |

**Exact list (2026-12-01), ablation-safe.** 220 entries, with the full file list
in the session scratchpad. Rules:
- always keep `latest`, the final iteration, and every checkpoint referenced by a
  config, eval JSON or ablation doc;
- Stage 3 and fine-tune runs keep the 50k/100k/150k/200k grid (the ablations
  compare at 200k, and the S2 probe uses 50k-200k) plus 500k;
- **Plan B NAFNet keeps every checkpoint** (it is the ablation reference);
- pre-training runs keep 50k + 100k;
- every run keeps its newest resume state;
- `sevdcpt/ablations/**` is untouched.

**Keep:**
- `severity_cdd11_lsdir_outdoor_v1` (ablations + reproducibility)
- `datasets/CDD11`
- `sevdcpt/ablations` (active)
- `wheelhouse` (environment rebuilds)
- every checkpoint named in configs or eval JSONs
