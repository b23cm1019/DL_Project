# Mixed-degradation benchmark on DIV2K-valid and Urban100: baselines and our method

**Branch:** `baselines-mixdeg`. Run every step from the repo root with `export PYTHONPATH=$PWD`, so that this checkout's `basicsr` is the one imported.

**Purpose of this document:** you prepare the data and run everything on your server with the code and configs in this branch, then send back the files listed in section 9. The design below is fixed. If any step does not run as written, stop and ask; do not work around it.

---

## 1. What we are producing

We are producing one results table on mixed degradations, per test set (DIV2K-valid, Urban100). The rows are:

| Row | Method | Notes |
|---|---|---|
| 1 | Restormer (Zamir et al., CVPR 2022) | trained from scratch by us |
| 2 | NAFNet (Chen et al., ECCV 2022) | trained from scratch by us |
| 3 | PromptIR (Potlapalli et al., NeurIPS 2023) | trained from scratch by us |
| 4 | Ours without conditioning | control: our method with the severity condition switched off |
| 5 | **Ours** (Arm F) | severity-map-conditioned Restormer |

AdaIR and MoCE-IR are planned for later and are **not** part of this round.

None of these methods has published numbers on this benchmark. All of them are therefore trained here, on identical data under one protocol, and scored by one evaluator on identical test images.

---

## 2. The renderer: ours, 6 types, used for training AND test

All degraded images, for training and for test, come from **our Sev10D renderer** (`sev10d/ops.py`, driven by `scripts/sev10d/render_plan.py`), restricted to **6 degradation types**:

| Type | Table label | Model (`sev10d/ops.py`) | Mild (bin 1) | Moderate (bin 2) | Severe (bin 3) |
|---|---|---|---|---|---|
| low light | LL | x = y / G · G^γ, G = guided-filtered max-RGB illumination | γ 1.5–2.0 | γ 2.0–2.5 | γ 2.5–3.0 |
| haze | H | x = T·y + A(1 − T), T = exp(−β·d), d from MiDaS depth, A 0.6–1.0 | β 0.29–0.52 | β 0.52–0.91 | β 0.91–1.56 |
| rain | R | streak layers; density, opacity and layer count from one level; angle ±30°, length 15–40, width 1–3 | level 0.20–0.26 | level 0.26–0.52 | level 0.52–0.72 |
| snow | S | x = y(1 − m) + m, masks recovered from Snow100K training pairs | small masks (S) | medium (M) | large (L) |
| noise | N | Gaussian | σ 10–20 | σ 20–35 | σ 35–55 |
| blur | B | defocus disk kernel (the analyzer's `defocus` type) | radius 1.8–3.2 | radius 3.2–5.9 | radius 5.9–14.4 |

**Facts that apply to every render:**

- **Severity bins:** the frozen table `sev10d_v1/calibration/severity_bins_v1_calibrated.yml`. Inside a bin, the parameter is drawn uniformly from the bin's range with a seed recorded per image.
- **Render order** (`sev10d.types.RENDER_ORDER`): low → rain → snow → haze → blur → noise. Scene effects come first, camera effects last.
- **Rules for combining types** (`sev10d.types`):
  - at most 5 types in one image;
  - rain and snow are never combined;
  - when 4 or more types are present, at most 2 of them are severe.
- **Clean images** are the Sev10D working copies: long side ≤ 720 px, area-downscaled, lossless PNG. Training and test images have the same scale.

---

## 3. Data splits

| Split | Clean images | Source |
|---|---|---|
| Train | DF2K: DIV2K 0001–0800 + Flickr2K, the 2,823 scenes of Sev10D v1's screened `train` split (668 DIV2K + 2,155 Flickr2K) | `sev10d_v1/sources/sources_v1.jsonl`, datasets `div2k,flickr2k` |
| Validation (monitoring only) | the 261 DF2K scenes of the v1 `val` split (disjoint from train) | same file |
| Test | DIV2K-valid 0801–0900 (100 images) and Urban100 img_001–100 (100 images) | public downloads |

Sev10D v1 already screened DIV2K-valid and Urban100 out of the training sources, using thumbnail NCC + dHash against every test ground truth. No test image, and no near-duplicate of one, is in the training or validation scenes.

**Training corpus:**

- **Size:** 40,000 training renders and 3,000 validation renders.
- **Mixes:** all 47 valid mixes of the 6 types, k = 1–5 types per image, with shares 20/30/25/15/10 %.
- **Severity, 1–3 types:** a mix cycles over all of its joint severity states.
- **Severity, 4–5 types:** each type's level is drawn independently, under the severe cap.
- **Weather:** haze, rain and snow are rendered only on outdoor scenes (Sev10D's CLIP routing).
- **Scene reuse:** each scene gets about 14 renders with different mixes. These are the same-scene partners our CutMix uses.
- **Feasibility:** checked with a planner dry-run (40k / 3k rows, all 2,823 scenes used, 47 mixes).

---

## 4. Test sets: 13 fixed settings, balanced severity

As in CDD-11, every test image is rendered once for every one of **13 fixed settings**. The result table therefore has 13 columns plus averages.

| Group | Settings |
|---|---|
| 6 single degradations | low, haze, rain, snow, noise, blur |
| 7 composites (UniRestorer's scenario list) | H-R, H-N, H-N-R, LL-H-N-R, LL-H-N-S, LL-H-N-B-R, LL-H-N-B-S |

That is 100 images × 13 settings × 2 test sets = **2,600 test images**.

**Severity assignment.** This is balanced and done separately for each test set and setting. Levels are not drawn purely at random.

- **Single settings:** the 100 images are split 34 / 33 / 33 over mild / moderate / severe.
- **Pairs and triples** (H-R, H-N, H-N-R): every joint combination of levels appears equally often, within one image. That is 9 combinations for a pair and 27 for a triple, and it also balances each type's own levels.
- **4–5 type settings** (LL-H-N-R, LL-H-N-S, LL-H-N-B-R, LL-H-N-B-S):
  - each type's own levels are balanced (33–34 images per level);
  - at most 2 types are severe in any image (the training cap);
  - the combinations themselves are a seeded shuffle.
- **Image-to-pattern assignment:** which image gets which level pattern is a seeded shuffle, so severity is not tied to image content.
- **Recording:** every test row records its per-type levels and exact parameters. A later per-level breakdown therefore needs no extra images.

**Declared choices:**

- All 13 settings are applied to all 200 test images, including indoor ones. Every column is then measured on the same images.
- Test images are working copies at long side 720, the same scale as training.

---

## 5. Our method on this benchmark: Stage 1 → cache → Stage 3

There is **no Stage 2**. Stage 2 exists only to adapt the analyzer to a benchmark whose images come from a different source. Here, training and test come from the same renderer as Stage 1.

1. **Stage 1: analyzer pre-training.** This is part of the proposed method.
   - **Network:** a Restormer trunk plus an encoder-tap severity head (`FeatureTapRestormer` + `DecoderTapSeverityHead`, 10-type output, 4 bins).
   - **Data:** the training corpus of section 3.
   - **Losses** (as in the 3D/5D Stage 1): pixel L1 (identity), per-type ordinal severity, presence, and dense per-cell presence + severity maps.
   - **Budget:** 100k updates.
2. **Cache.** The frozen Stage 1 analyzer runs once on every training and validation image. It stores the image-level logits and the 8 × 8-px-cell map logits (`scripts/sev10d/cache_logits.py`).
3. **Stage 3: the restorer** (Arm F, unchanged from our CDD-11 method).
   - **Network:** a Restormer conditioned by the cached map through per-cell FiLM at encoder and decoder sites (`SeverityConditionedMapRestormer`).
   - **Initialisation:** the Stage 1 net_g.
   - **Losses:** L1 + 0.5 × global FFT amplitude + 1.0 × local phase-aware high-band FFT, plus KL 0.01.
   - **CutMix:** same-scene CutMix with probability 0.5 and box area 15–60 %. A box from another render of the same clean scene is pasted in, so the ground truth is unchanged, and its cached map cells are pasted with it.
   - **Budget:** 100k updates.
4. **Control: ours without conditioning.** Stage 3 with `condition_mode: none`. Same initialisation, data, losses, CutMix and schedule. Ours minus this row is what the severity condition adds.

At test time the analyzer runs on the test image itself; nothing is cached for the test.

---

## 6. Fair-comparison protocol: training setup and budget

**Shared by all 5 rows (identical):**

| Item | Value |
|---|---|
| training images | the same 40k-render corpus (section 3) |
| updates | 100,000 optimizer updates |
| batch | 16 random 256 × 256 crops per update, flips + 90° rotations |
| weight averaging | EMA 0.999; the EMA weights are evaluated |
| numerics | bf16 autocast, fp32 optimizer; seed 0 |
| checkpoint evaluated | the final one (100k) only; no best-checkpoint selection |
| validation | the held-out val split, every 10k updates, for monitoring only |
| test | the same 2,600 images, the same evaluator, the same metric |

**Per method, each paper's official recipe:**

| Row | Config | Params | Loss | Optimizer | LR schedule | Grad clip |
|---|---|---|---|---|---|---|
| Restormer | `options/mixdeg/baselines/train_Restormer.yml` | 26.1M | L1 | AdamW 3e-4, β (0.9, 0.999), wd 1e-4 | cosine → 1e-6 | 0.01 |
| NAFNet | `options/mixdeg/baselines/train_NAFNet.yml` | 67.9M | PSNR loss | AdamW 1e-3, β (0.9, 0.9), wd 1e-3 | cosine → 1e-7 | none |
| PromptIR | `options/mixdeg/baselines/train_PromptIR.yml` | 35.4M | L1 | AdamW 2e-4 | 10k linear warm-up, cosine → 1e-6 | none |
| Ours w/o cond. | `options/mixdeg/ours/stage3_mixdeg_restormer_f_nocond_100k.yml` | 26.8M | L1 + 0.5 FFT + 1.0 local FFT | AdamW 3e-4 | cosine → 1e-6 | 0.01 |
| Ours | `options/mixdeg/ours/stage3_mixdeg_restormer_f_100k.yml` | 26.8M + analyzer (`analysis_M` in the eval JSON) | L1 + 0.5 FFT + 1.0 local FFT + 0.01 KL | AdamW 3e-4 | cosine → 1e-6 | 0.01 |

**Notes on the recipes:**

- **Restormer:** its official recipe is two cosine cycles with progressive patch sizes over 300k updates; here it is one cycle over 100k. Its architecture is the same as our restorer's.
- **NAFNet:** verify the recipe against `options/train/GoPro/NAFNet-width64.yml` in github.com/megvii-research/NAFNet before launching. `train_size: [1,3,256,256]`.
- **PromptIR:** the official recipe warms up for 15 of 150 epochs (10 %).
- **Same-scene CutMix:** only the two "ours" rows use it, because it is part of our method. The baselines use their official recipes, which have no CutMix.

**Disclosed in the paper:**

- the Stage 1 compute (analyzer pre-training, ~30 GPU-h) and the analyzer parameters;
- the baselines start from scratch;
- the nocond control shows how much of the gain is due to conditioning rather than to the initialisation.

**If a GPU runs out of memory:** set `batch_size_per_gpu: 8` + `accumulation_steps: 2` (same 16 crops per update). Report it.

---

## 7. Step-by-step

Every script and config named here is in the branch. Steps 1–4 are data preparation, CPU-only except the depth model in step 3. Steps 5–9 train and evaluate.

### 7.0 Environment and paths (set once per shell)

```bash
cd <repo checkout, branch baselines-mixdeg>
export PYTHONPATH=$PWD                     # this checkout's basicsr / sev10d / mixdeg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # for the CPU render steps
V1=<folder>/sev10d_v1                      # Sev10D v1 files from us (section 8)
C=<folder>/mixdeg_corpus                   # rendered training corpus (packs)
R=<folder>/mixdeg_bench                    # exported PNGs + manifests, and the test sets
E=<folder>/mixdeg_experiments              # checkpoints, caches, eval outputs
BINS=$V1/calibration/severity_bins_v1_calibrated.yml
export SEV10D_REMAP="/MIXDEG_ROOT=$R;/MIXDEG_CORPUS=$C;/MIXDEG_EXP=$E;/scratch/p26cs0003/krish=$(dirname $V1)"
```

`SEV10D_REMAP` rewrites the placeholder paths in the configs, and our cluster's paths inside the v1 files, to yours. Every launcher and reader applies it, so keep it exported for every step.

### 7.1 Training plan (1 min)

```bash
python scripts/sev10d/build_plan.py --root $C --sources $V1/sources/sources_v1.jsonl --types mixdeg \
  --datasets div2k,flickr2k --train 40000 --val 3000 --max-mix-per-scene 4 --cap-hq 30 --val-cap-hq 30
```

Check `$C/plans/summary.json`. It should show 40,000 train and 3,000 val rows, 47 mixes, and 2,823 train / 261 val scenes.

### 7.2 Render the corpus (CPU, 2–4 h on 30 cores)

```bash
A="--root $C --assets $V1/assets --bins $BINS"; NS=60; N=30; mkdir -p $C/logs
seq 0 $((NS-1)) | xargs -P $N -I{} sh -c "python scripts/sev10d/render_plan.py $A --shard-index {} --num-shards $NS > $C/logs/render_{}.log 2>&1"
grep -l Traceback $C/logs/render_*.log      # must print nothing
python scripts/sev10d/finalize_render.py --root $C --workers $N
seq 0 $((NS-1)) | xargs -P $N -I{} sh -c "python scripts/sev10d/render_maps.py $A --shard-index {} --num-shards $NS > $C/logs/maps_{}.log 2>&1"
grep -l -E "Traceback|AssertionError" $C/logs/maps_*.log      # must print nothing
python scripts/sev10d/render_maps.py $A --finalize
```

- **Outputs:** `$C/data/manifests/{train,val}.jsonl`, the image packs, `$C/data/maps/{train,val}.jsonl`, and `map_edges.json`.
- **Map check:** `render_maps.py` re-renders every image and asserts that it is pixel-identical to the pack.
- **Resuming:** rerun a failed shard with the same command.

### 7.3 Test sets (~1 h, one GPU for the depth model)

Download DIV2K-valid HR (`0801.png` … `0900.png`) and Urban100 HR. Name the Urban100 files `img_001.png` … `img_100.png`; if your download names them `img_001_SRF_4_HR.png`, rename them.

```bash
python scripts/mixdeg/build_test_set.py --out $R/test --v1 $V1 --bins $BINS \
  --div2k_valid <DIV2K_valid_HR folder> --urban100 <Urban100 HR folder>
```

**What the script does:**

- **Working copies:** long side 720, the same as the training scenes.
- **Light map:** as in Sev10D `prepare_assets.py`.
- **Depth:** MiDaS DPT_Large through torch.hub. The weights (1.3 GB) download on the first run. Each depth map is saved, and a rerun reuses it.
- **Snow masks:** from `$V1/assets`, the same bank as training.
- **Renders:** the 13 settings with balanced levels (section 4).

**Outputs:**

- `$R/test/<bench>/gt/*.png` and `$R/test/<bench>/<setting>/*.png`;
- `$R/test/manifests/test_div2k.jsonl` and `test_urban100.jsonl`, 1,300 rows each;
- `$R/test/test_summary.json`, with the level counts per setting, the max severe count (must be ≤ 2) and the manifest sha256.

### 7.4 Export the training corpus to PNG + manifests (~1 h)

```bash
python scripts/mixdeg/export_corpus.py --corpus $C --out $R --val_per_setting 6 --workers 16
```

**Outputs:**

- `$R/{train,val}/lq/<plan_id>.png` and `$R/{train,val}/gt/<scene_id>.png`;
- `$R/manifests/train.jsonl` (40,000) and `val.jsonl`, the first 6 renders per mix, ~280 rows;
- `$R/corpus_export_summary.json`.

The PNG bytes are copied out of the packs, not re-encoded. All five rows therefore train on identical pixels.

### 7.5 Baselines × 3 (independent; 1–1.5 days each on one GPU)

```bash
for M in Restormer NAFNet PromptIR; do
  CONFIG=options/mixdeg/baselines/train_$M.yml SEV10D_ENV=<your env script> SMOKE_ITERS=200 bash slurm/sev10d/train.sh   # smoke first
  CONFIG=options/mixdeg/baselines/train_$M.yml SEV10D_ENV=<your env script> bash slurm/sev10d/train.sh
done
```

- **Launching:** run the three full runs in parallel: as separate `sbatch` jobs, or `bash` with `CUDA_VISIBLE_DEVICES` set per GPU.
- **Your cluster:** edit the `#SBATCH` lines of `slurm/sev10d/train.sh` (partition, nodelist, log paths), or launch it with `bash`.
- **Env script:** `SEV10D_ENV` is a script that activates your Python env.
- **Resuming:** `AUTO_RESUME=1` resumes from the last saved state.
- **Ports:** each config has its own master port (29801–29803, 29810, 29812, 29813), so parallel runs do not clash.

### 7.6 Our Stage 1: analyzer pre-training (~30 h)

```bash
CONFIG=options/mixdeg/ours/stage1_mixdeg_restormer_enctap.yml SEV10D_ENV=<your env script> SMOKE_ITERS=200 bash slurm/sev10d/train.sh
CONFIG=options/mixdeg/ours/stage1_mixdeg_restormer_enctap.yml SEV10D_ENV=<your env script> bash slurm/sev10d/train.sh
```

- **Data:** it reads the packs and maps in `$C` directly (Stream B: 16 renders per update, gradient accumulation 2).
- **Outputs:** `$E/MixDeg_Stage1_Restormer_EncTap/models/net_g_latest.pth` and `net_extractor_latest.pth`.

### 7.7 Cache the Stage 1 logits (1–2 h, one GPU)

```bash
S1=$E/MixDeg_Stage1_Restormer_EncTap/models
for SPLIT in train val; do
  python scripts/sev10d/cache_logits.py --config options/mixdeg/ours/stage1_mixdeg_restormer_enctap.yml \
    --generator $S1/net_g_latest.pth --extractor $S1/net_extractor_latest.pth \
    --train_manifest $R/manifests/$SPLIT.jsonl --out $E/cache_$SPLIT
done
```

**Outputs:**

- `$E/cache_train/manifests/train_full.jsonl`: the Stage 3 training rows, each with image logits and an 8 × 8-cell map;
- `$E/cache_val/manifests/monitor.jsonl`: the Stage 3 validation rows.

A rerun resumes after the last complete shard.

### 7.8 Our Stage 3 and the nocond control (parallel; ~1.5 days each)

```bash
for CFG in stage3_mixdeg_restormer_f_100k stage3_mixdeg_restormer_f_nocond_100k; do
  CONFIG=options/mixdeg/ours/$CFG.yml SEV10D_ENV=<your env script> SMOKE_ITERS=200 bash slurm/sev10d/train.sh
  CONFIG=options/mixdeg/ours/$CFG.yml SEV10D_ENV=<your env script> bash slurm/sev10d/train.sh
done
```

- **Initialisation:** both runs start from the Stage 1 `net_g`. The log reports the condition modules as missing keys; this is expected, and there should be 0 unexpected keys.
- **Experiment folders:** `$E/MixDeg_Ours_ArmF_100k` and `$E/MixDeg_Ours_ArmF_nocond_100k`.

**Wall clock:** with 4 GPUs, steps 7.5 and 7.6 run together, then 7.8. The whole run takes about 3–4 days after the data steps.

### 7.9 Evaluate all 5 rows (1–3 GPU-h per method)

Use the final checkpoint (`net_g_100000.pth`, EMA weights) and the whole image (`--tile 0`, the default).

```bash
T="$R/test/manifests/test_div2k.jsonl $R/test/manifests/test_urban100.jsonl"
for M in Restormer NAFNet PromptIR; do
  python scripts/mixdeg/evaluate_mixdeg.py --config options/mixdeg/baselines/train_$M.yml \
    --ckpt $E/MixDeg_${M}_100k/models/net_g_100000.pth --tag ${M,,} --out_dir $E/eval --manifest $T
done
S1=$E/MixDeg_Stage1_Restormer_EncTap/models
A1="--analysis_config options/mixdeg/ours/stage1_mixdeg_restormer_enctap.yml --generator $S1/net_g_latest.pth --extractor $S1/net_extractor_latest.pth"
python scripts/mixdeg/evaluate_mixdeg.py --config options/mixdeg/ours/stage3_mixdeg_restormer_f_100k.yml \
  --ckpt $E/MixDeg_Ours_ArmF_100k/models/net_g_100000.pth --tag ours --out_dir $E/eval $A1 --manifest $T
python scripts/mixdeg/evaluate_mixdeg.py --config options/mixdeg/ours/stage3_mixdeg_restormer_f_nocond_100k.yml \
  --ckpt $E/MixDeg_Ours_ArmF_nocond_100k/models/net_g_100000.pth --tag ours_nocond --out_dir $E/eval $A1 --manifest $T
```

The nocond row also takes `$A1`: the evaluator always runs the analyzer for this network type, and `condition_mode: none` ignores what the analyzer outputs.

**What the evaluator computes:**

- **Metric:** basicsr `calculate_psnr` / `calculate_ssim` on the whole image, against the clean working copy: RGB, crop border 0, output clamped and uint8-rounded. This is the same metric code as our CDD-11 evaluator.
- **Analyzer for "ours":** the frozen Stage 1 analyzer runs on each test image. Nothing is cached for the test.
- **Output:** `$E/eval/<tag>.json` and `.csv`, containing:
  - the 13 per-setting means;
  - per test set, `avg_singles`, `avg_composites` and `avg_all`;
  - `by_level`, the mean PSNR per type and level;
  - per-image records, for paired significance tests.

---

## 8. Inputs and disk

| Item | Size | Source |
|---|---|---|
| Sev10D v1 `sources/sources_v1.jsonl`, `assets/` (clean / light / depth packs, snow-mask bank), `calibration/severity_bins_v1_calibrated.yml` | ~12 GB | copy from our cluster: section 8.1 |
| DIV2K-valid HR (0801–0900) | ~0.4 GB | https://data.vision.ee.ethz.ch/cvl/DIV2K/ (`DIV2K_valid_HR.zip`) |
| Urban100 HR | ~0.1 GB | any standard SR benchmark mirror (e.g. the Huang et al. 2015 release) |
| MiDaS DPT_Large weights | 1.3 GB | torch.hub downloads them in step 7.3 |
| repo, branch `baselines-mixdeg` | – | GitHub |

DIV2K-train, Flickr2K and Snow100K are **not** needed as raw downloads. The training renders read the clean images and snow masks from the v1 asset packs.

### 8.1 Getting the Sev10D v1 files onto your server

These files are not on GitHub. Copy them from our cluster with `rsync` over SSH:

- **`<user>`:** the cluster user name;
- **`<cluster address>`:** the cluster login address (SSH port 22);
- **`<src>`:** the cluster folder that holds `sev10d_v1`.

All three, and the password, are sent to you separately. Do not write the password into any file or script.

Set the three values once in your shell:

```bash
U=<user>; H=<cluster address>; SRC=<src>
```

**First check that your server can reach our cluster.** The address is on the institute network, so it works only from a machine on that network or on the institute VPN.

```bash
ssh $U@$H "ls -l $SRC/sev10d_v1/assets/"
```

Read the result:

- **It asks for the password and then lists the pack files:** you can copy. Go on to the next block.
- **It times out or the connection is refused:** your server cannot reach the cluster. Stop and tell us; we will send the files another way.

**Copy the files.** The command keeps the folder layout and asks for the password. If the connection drops, run it again and it continues.

```bash
DEST=<folder on your server>        # the files land in $DEST/sev10d_v1/...
rsync -avR --partial --progress \
  $U@$H:$SRC/./sev10d_v1/sources/sources_v1.jsonl \
  $U@$H:$SRC/./sev10d_v1/assets \
  $U@$H:$SRC/./sev10d_v1/calibration/severity_bins_v1_calibrated.yml \
  $DEST/
```

The parts of the command:

- **`-a`:** copy recursively, keeping sizes and dates.
- **`-v` / `--progress`:** show each file and its speed.
- **`-R` with `/./`:** recreate the path after `/./`, so the files land in `$DEST/sev10d_v1/...`.
- **`--partial`:** a broken transfer resumes instead of restarting. This matters for `clean.pack`, which is 8.5 GB.

**Check the copy.** `rsync` already verifies a checksum for every file. Also compare the byte sizes:

```bash
ls -l $DEST/sev10d_v1/assets/ $DEST/sev10d_v1/sources/ $DEST/sev10d_v1/calibration/
```

| File | Bytes |
|---|---|
| `assets/clean.pack` | 8492761521 |
| `assets/light.pack` | 1618990350 |
| `assets/snow.pack` | 1288045626 |
| `assets/depth.pack` | 629625443 |
| `assets/source_assets.jsonl` | 6118025 |
| `assets/snow_masks.jsonl` | 1302210 |
| `sources/sources_v1.jsonl` | 6095652 |
| `calibration/severity_bins_v1_calibrated.yml` | 2007 |

**Set the path in step 7.0.** Set `V1=$DEST/sev10d_v1` and keep the folder name `sev10d_v1`. The `SEV10D_REMAP` line in 7.0 maps our cluster's paths, which are stored inside `source_assets.jsonl`, to `$(dirname $V1)`. The packs then resolve on your server without edits.

**Disk:**

| Item | Size |
|---|---|
| corpus packs + maps (`$C`) | ~18 GB |
| PNG export (`$R/train`, `$R/val`) | ~25 GB |
| test sets (`$R/test`) | ~3 GB |
| logits caches (`$E/cache_*`) | ~12 GB |
| checkpoints | ~1 GB per run |

---

## 9. What to report back

1. Every `eval/<tag>.json` and `.csv`: 5 methods × both test sets.
2. The training logs of all runs, plus Stage 1 validation.
3. The plan `summary.json`, the test-set summary, and the sha256 of every manifest (printed by the export step).
4. Any deviation: OOM fallback, compile disabled, a crash and resume.

**Main table, per test set:**

- rows: the 5 methods;
- columns: the 13 settings as PSNR / SSIM, then the 6-single average, the 7-composite average and the 13-setting average;
- the parameter count, with the analyzer shown separately.

**Appendix table:** each method's average at mild, moderate and severe. It is computed from the per-image records; no extra runs are needed.

---

## 10. Rules

- Full test sets only, with all 2,600 images.
- Final checkpoints only. No reruns chosen by test score.
- Seed 0 for every method, one run each.
- Report every finished run, including worse ones.
- Do not change any config value except the OOM fallback in section 6, and report that if used.
