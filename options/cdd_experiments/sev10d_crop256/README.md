# Crop arms V1 / V2 on the new server (S1 recipe with 256 crops; + FFT loss)

Both start from scratch at the same point as S0 / S1: EncTap Stage 2 weights
(`experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models/net_g_latest.pth`) and the same EncTap logits cache
(`sev10d_v1/stage3_cdd11_restormer_enctap_logits`). No Stage 1, Stage 2 or cache step is re-run.

| Arm | Config | Change vs its base | Compared with |
|---|---|---|---|
| S1 (exists) | `../sev10d_signal_ablation/restormer_s1_enctap_map_500k.yml` | crop 128, batch 32, L1 only | S0 |
| **V1** | `restormer_s1_enctap_map_c256b16_500k.yml` | S1 with crop **256**, batch **16** | S1 (larger crop) |
| **V2** | `restormer_s1_enctap_map_c256b16_fft05_500k.yml` | V1 + `fft_loss_weight: 0.5` | V1 (FFT loss) |

Everything else matches S1. That includes the map FiLM network, calibrator / gate / null / KL 0.01, AdamW 3e-4,
750k cosine stopped at 500k, EMA, grad clip, bf16 + fused LN + compile, seed 0, and the monitor split.
Per update, V1 / V2 process 2x S1's pixels (16 x 256^2 vs 32 x 128^2): ~0.7 s on a 96 GB Blackwell, so
100k ~20 h and 500k ~4 days. Slower GPUs take proportionally longer.

## Train (one GPU each; setup as in ../sev10d_signal_ablation/README.md section 0)

```bash
D=options/cdd_experiments/sev10d_crop256
# smoke test first (200 updates, separate *_smoke dir): checks memory at batch 16 x 256 and the FFT term
CUDA_VISIBLE_DEVICES=0 SMOKE_ITERS=200 CONFIG=$D/restormer_s1_enctap_map_c256b16_fft05_500k.yml bash slurm/sev10d/train.sh

mkdir -p logs
CUDA_VISIBLE_DEVICES=0 SEV10D_PORT=29675 CONFIG=$D/restormer_s1_enctap_map_c256b16_500k.yml \
  nohup bash slurm/sev10d/train.sh > logs/v1_c256b16.out 2>&1 &
CUDA_VISIBLE_DEVICES=1 SEV10D_PORT=29676 CONFIG=$D/restormer_s1_enctap_map_c256b16_fft05_500k.yml \
  nohup bash slurm/sev10d/train.sh > logs/v2_c256b16_fft05.out 2>&1 &
```

- Out of memory at batch 16: set `batch_size_per_gpu: 8` and `accumulation_steps: 2` (effective batch stays 16).
  This is exact. The iteration counter counts optimizer updates, each micro-batch loss is divided by the number of
  accumulation steps, and grad clip / optimizer step / EMA run once per update. Restormer has no BatchNorm, so 8 x 2
  equals 16 x 1 up to float summation order. As run: **V2 on the new server's A100 (80 GB) uses 8 x 2** (16 did not
  fit); **V1 on the old cluster's 96 GB Blackwell uses 16 x 1**, with the logits cache regenerated there by the same
  code from the same Stage 2 checkpoint (float differences of about 1e-3 are possible; not byte-identical).
- Resume: the same command with `AUTO_RESUME=1`.
- **FFT check (V2), after ~1k updates:** `grep "iter:" <exp>/train_*.log | tail -1`. `0.5 * l_fft` should be roughly
  0.2-0.4 of `l_pix`. If it is far outside that range, report it before continuing.

## Evaluate (full CDD-11 test, paired), at 100k and 500k

```bash
E=/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models
X=/scratch/p26cs0003/krish/sevdcpt/experiments
COMMON="--mode full --backbone restormer --num_types 10 --analysis_config options/sev10d/stage2_cdd_restormer_enctap.yml \
  --generator $E/net_g_latest.pth --extractor $E/net_extractor_latest.pth --out_dir /scratch/p26cs0003/krish/sevdcpt/eval --map"
python scripts/evaluate_cdd11_full.py $COMMON --ckpt $X/SevFull_PlanB_Restormer_S1_EncTapMap_C256B16_500k/models/net_g_100000.pth \
  --tag v1_c256b16_100k --error_bands
python scripts/evaluate_cdd11_full.py $COMMON --ckpt $X/SevFull_PlanB_Restormer_S1_EncTapMap_C256B16_FFT05_500k/models/net_g_100000.pth \
  --tag v2_c256b16_fft05_100k --error_bands
python scripts/paired_compare.py v1_c256b16_100k s1_enctap_map_100k          # larger crop
python scripts/paired_compare.py v2_c256b16_fft05_100k v1_c256b16_100k       # FFT loss
```

`--error_bands` also prints how each model's error splits into dc / low / mid / high frequencies. Compare these
with S1's error bands (`run_prelaunch_tests.sh bands`) to see which frequencies the crop and the FFT loss changed.

## V3 = V2 + same-scene CutMix (`restormer_s1_enctap_map_c256b16_fft05_cutmix_500k.yml`)

V3 - V2 = CutMix only (the config is written for the new server's A100: 8 x 2, as V2 runs there; port 29677).
For half the crops, `SeverityMapConditionedPairedDataset._cutmix` pastes a box (15-60 % of the crop, aspect 1/2-2)
from **another CDD-11 setting of the same scene**, cropped at the same place. All 11 settings of a training
scene share one clean image, so the GT is unchanged and the box edge is a change of degradation only. The box edges
lie on the crop's 8 px map cells, so the cached map cells are pasted with it (the logits cache is reused unchanged).
Image-level logits = log of the area-weighted mix of the two images' bin probabilities. With `cutmix_prob` unset
(V1 / V2 / S1) the dataset draws exactly the same random numbers as before.
Ablation: `cutmix_scene: cross` (a box of another scene, GT box pasted too), 100k only.

### Before launching V3 on the new server (checks that need its files: its cache, composite set, V2 checkpoints)

Copy these 5 files from the old cluster (all other code is unchanged since commit 3b76d64):

| File | md5 on the old cluster |
|---|---|
| `basicsr/data/severity_conditioned_paired_dataset.py` | `b25151e7a2aec1ceeceb0e26dfcab726` |
| `options/cdd_experiments/sev10d_crop256/restormer_s1_enctap_map_c256b16_fft05_cutmix_500k.yml` | `a22e3f0ef61aa65d28fbc7cf42bfc63c` |
| `scripts/sev10d/check_cutmix.py` | `e590bf4e7ea3d5f02ade7b136e86cbe4` |
| `scripts/evaluate_cdd11_full.py` | `4e479b577e3bea8f5644d62df22f5be6` |
| `scripts/paired_compare.py` | `b9d53996fe296851431a054cc4245422` |

Run everything below in the training environment with `SEV10D_REMAP` exported, as for V2. Each step lists what
it must show before V3 is launched.

```bash
D=options/cdd_experiments/sev10d_crop256; CFG=$D/restormer_s1_enctap_map_c256b16_fft05_cutmix_500k.yml
# 0. code: md5s as in the table; the files V3 imports are as at 3b76d64. After a git pull of the V3 commit this lists
#    only basicsr/data/sev10d_dataset.py and basicsr/models/sev10d_model.py (Stage 2 CutMix; unused by Stage 3)
md5sum basicsr/data/severity_conditioned_paired_dataset.py $CFG scripts/sev10d/check_cutmix.py \
  scripts/evaluate_cdd11_full.py scripts/paired_compare.py
git diff --stat 3b76d64 -- basicsr/data/sev10d_dataset.py basicsr/data/transforms.py sev10d/pack.py sev10d/types.py \
  basicsr/models/severity_full_finetune_model.py
# 1. data path on THIS server's cache (CPU, ~5-10 min): must end with ALL CHECKS PASSED
python scripts/sev10d/check_cutmix.py --config $CFG
```

1. `check_cutmix.py` output:
   - `13013` rows, `1183` scenes, `[11]` settings per scene.
   - Checks 1 and 2 `ok`. Area mean about 0.38, range about [0.15, 0.6].
   - Loader time per batch of 8 at `cutmix_prob 0.5` within about 20 % of `0.0`, and well below V2's seconds per
     update on this server (V2's log shows it).
   - The run on the old cluster gave all checks passed, area 0.385 [0.146, 0.606], loader 0.41 vs 0.48 s per batch.
2. Look at the 8 strips it writes to `analysis/cutmix_check/`:
   - The pasted box (green) should be a different degradation of the same scene, and the GT a clean image of it.
   - The presence maps should change exactly at the box (e.g. rain map black inside a box of `low_haze`).
3. Composite test set and `--regions` end to end. This could not be run on the old cluster, which has no composite
   set. Use V2's newest checkpoint:
   ```bash
   wc -l /scratch/p26cs0003/krish/datasets/CDD11/test_composite/manifest.jsonl       # 1000 (after SEV10D_REMAP)
   head -1 /scratch/p26cs0003/krish/datasets/CDD11/test_composite/manifest.jsonl | grep -o '"mask_path"'
   # E, X, COMMON as in "Evaluate" above
   python scripts/evaluate_cdd11_full.py $COMMON --ckpt <V2 newest net_g_*.pth> --tag regions_dryrun \
     --manifest /scratch/p26cs0003/krish/datasets/CDD11/test_composite/manifest.jsonl --regions --limit_per_setting 3
   python scripts/paired_compare.py regions_dryrun regions_dryrun psnr_edge     # diff +0.000: the metric path works
   ```
   - Expect a `region PSNR` table with A side / B side / edge per pair.
   - The A and B sides should usually be above the edge.
   - Delete `regions_dryrun.*` from the eval folder afterwards.
4. Smoke test (200 updates, separate `*_smoke` directory), on the GPU V3 will use:
   ```bash
   CUDA_VISIBLE_DEVICES=<free gpu> SMOKE_ITERS=200 CONFIG=$CFG bash slurm/sev10d/train.sh
   ```
   - It must start from EncTap Stage 2: the log shows the Stage 2 `pretrain_network_g` path and the same parameter
     groups as V2.
   - Peak memory should be about V2's (CutMix adds no GPU memory).
   - `l_pix` and `l_fft` should be finite and near V2's first logged values (slightly higher is fine: mixed crops
     are harder).
   - `time (data)` should be about 0.
   - `torch.compile` should succeed.
5. Launch conditions:
   - The GPU is free and V2 keeps its own GPU.
   - Port 29677 is free: `ss -ltn | grep 29677` prints nothing.
   - The experiments folder has space for 20 checkpoints plus states: `df -h /scratch/...`.
   - Note V2's current iteration and s/update, so V3 and V2 can later be compared at equal iterations.

```bash
CUDA_VISIBLE_DEVICES=<free gpu> SEV10D_PORT=29677 CONFIG=$CFG \
  nohup bash slurm/sev10d/train.sh > logs/v3_c256b16_fft05_cutmix.out 2>&1 &
```

Check again after ~1k updates:
- `time (data)` should still be about 0.
- `l_pix` should be close to V2's at the same iteration (a little higher is expected).
- `0.5 * l_fft` should be 0.2-0.4 of `l_pix`, as for V2.

### Measuring V3 against V2 (same iteration, 100k and 500k; every number paired per image)

```bash
COMMON="--mode full --backbone restormer --num_types 10 --analysis_config options/sev10d/stage2_cdd_restormer_enctap.yml \
  --generator $E/net_g_latest.pth --extractor $E/net_extractor_latest.pth --out_dir /scratch/p26cs0003/krish/sevdcpt/eval --map"
V2=$X/SevFull_PlanB_Restormer_S1_EncTapMap_C256B16_FFT05_500k/models/net_g_100000.pth
V3=$X/SevFull_PlanB_Restormer_S1_EncTapMap_C256B16_FFT05_CutMix_500k/models/net_g_100000.pth
C=(--manifest /scratch/p26cs0003/krish/datasets/CDD11/test_composite/manifest.jsonl --regions)
# 1. CDD-11, full 2,200 (expect about 0; a loss > 0.1 dB is a cost to report)
python scripts/evaluate_cdd11_full.py $COMMON --ckpt $V3 --tag v3_cutmix_100k --error_bands
python scripts/paired_compare.py v3_cutmix_100k v2_c256b16_fft05_100k
# 2. same-scene composites (1,000; soft masks V3 never saw), whole image and per region
python scripts/evaluate_cdd11_full.py $COMMON --ckpt $V2 --tag comp_v2_100k "${C[@]}"
python scripts/evaluate_cdd11_full.py $COMMON --ckpt $V3 --tag comp_v3_100k "${C[@]}"
for m in psnr psnr_a psnr_b psnr_edge; do python scripts/paired_compare.py comp_v3_100k comp_v2_100k $m; done
# 3. does V3 use the map more? map gain = full - flat, V3's should exceed V2's (S1 at 100k: +0.14)
python scripts/evaluate_cdd11_full.py $COMMON --ckpt $V2 --tag comp_v2_100k_flat --map_mode flat "${C[@]}"
python scripts/evaluate_cdd11_full.py $COMMON --ckpt $V3 --tag comp_v3_100k_flat --map_mode flat "${C[@]}"
python scripts/paired_compare.py comp_v2_100k comp_v2_100k_flat
python scripts/paired_compare.py comp_v3_100k comp_v3_100k_flat
```

## V3 with a new analyzer: Stage 2 + same-scene CutMix (old cluster, A6000)

Config `options/sev10d/stage2_cdd_restormer_enctap_cutmix.yml` is the old Stage 2 config with only these changes:
`cutmix_prob 0.5` / `cutmix_area [0.15, 0.6]` on the CDD-11 stream, plus name, paths and port 29753.
- Unchanged from the old run: same init, same trainable set (encoder + latent + head), same losses, 50k updates.
- 8 x 2 batch: the original Stage 2 also ran 8 x 2, on a Blackwell (job 49343), copying the earlier 2-GPU x 8
  Restormer Stage 2. It was not a memory workaround.
- What CutMix does: CDD-11 crops get a cell-aligned box of another setting of the same scene. Every cell gets an
  exact presence label (target 4 = present, severity unknown: presence BCE only, no ordinal term). The image label
  is the union of both regions.
- Not changed: Stream B replay. Code: `Sev10DDataset._cutmix_cdd`, `_Sev10DAnalysis._dense_loss`.
- Estimated time: ~20-25 h on an A6000. The original was 9.9 h on a Blackwell; the A6000 figure is a guess.

```bash
S2=options/sev10d/stage2_cdd_restormer_enctap_cutmix.yml
SX=/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap_CutMix/models
# 1. smoke (200 updates, *_smoke dir); then the full run (train.sh defaults: phd, cn07, 16 CPUs, 64G, 4 days)
sbatch --job-name=s2_cm_smoke --time=0-01:00:00 --export=ALL,CONFIG=$S2,SMOKE_ITERS=200 slurm/sev10d/train.sh
sbatch --job-name=s2_cutmix --export=ALL,CONFIG=$S2 slurm/sev10d/train.sh
# 2. cache with the new analyzer (2.5 h on an A6000; refuses to overwrite)
sbatch --job-name=s10_logits_cm --partition=phd --nodelist=cn07 --gres=gpu:1 --cpus-per-task=4 --mem=32G \
  --time=0-06:00:00 --output=/scratch/p26cs0003/krish/logs/s10_logits_cm_%j.out \
  --error=/scratch/p26cs0003/krish/logs/s10_logits_cm_%j.err --wrap "cd $PWD && source slurm/_cluster_env.sh && \
  python scripts/sev10d/cache_logits.py --config $S2 --generator $SX/net_g_latest.pth \
  --extractor $SX/net_extractor_latest.pth --out /scratch/p26cs0003/krish/sev10d_v1/stage3_cdd11_restormer_enctap_cutmix_logits"
# 3. go / no-go: composite localization with the new analyzer vs the old one
#    (old, from the new server: low-light AUC 0.51, haze 0.95-0.96, rain presence 0.001 next to snow)
python scripts/sev10d/cdd_composites.py build                       # once on this cluster (seeded, ~5 min CPU)
# check needs a GPU (~5 min): run it in the cache job's GPU slot or with srun --overlap inside a running job
python scripts/sev10d/cdd_composites.py check --generator $SX/net_g_latest.pth --extractor $SX/net_extractor_latest.pth \
  --analysis_out /scratch/p26cs0003/krish/analysis/composites_s2cutmix
```

- What the smoke run must show:
  - The log says `Frozen backbone parameters: 7.97M`, as in the original.
  - `l_dense` is non-zero.
  - `l_weak` is noisier than in the original run: it averages over only the unmixed CDD-11 crops. Mixed crops
    go to `l_dense`.
  - Smoke run, 2026-12-09 (job 49716): passed. 1.17 s per update on an A6000, about 16 h for 50k. Losses at
    update 200 were close to the original's.
  - Memory fits on the A6000.
- Gate before any Stage 3 run:
  - Low-light AUC clearly above 0.51 (target > 0.8).
  - Rain presence next to snow no longer about 0.
  - Haze not worse.
  - The full Stage 2 validation (type F1, Stream B severity) about equal to the original run's last validation.
- Stage 3 config: written once the start point is chosen. It is V3's config with the new cache manifest, and either
  the old or the new Stage 2 `net_g` as `pretrain_network_g`.
