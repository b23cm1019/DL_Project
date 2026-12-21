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

## Cross-server consistency checks (V1 100k: same average, per-setting differences up to 0.17 dB)

The V1 `net_g_100000.pth` evaluation gave 29.09 on the old cluster and 29.08 on the new server. Per setting the two
differ by up to 0.17 dB, in both directions (haze_rain 30.55 vs 30.38, low_rain 26.19 vs 26.04).

On the old cluster, numeric noise is about 1000 times smaller than that:
- V1 re-evaluated on a Blackwell with torch 2.11 vs the full run on an A6000 with torch 2.1.2: per-image PSNR
  differs by at most 0.0045 dB (mean 0.0008, 33 images).
- Plan B 100k evaluated twice: setting means differ by 0.0002 dB at most.

So an input probably differs on the new server. Run these checks there (with `SEV10D_REMAP` exported) and compare
with the old-cluster values below. **Compare numbers only within one server until all of them match.**

```bash
EV=<eval folder of the new server>      # where v1_c256b16_100k.json and v2_c256b16_fft05_100k.json are
V1=<the V1 net_g_100000.pth that was evaluated: see "ckpt" printed by check 2>
E=/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models
R() { python -c "import sys; sys.path.insert(0, '.'); from sev10d.pack import remap; print(remap(sys.argv[1]))" "$1"; }
# 1. weights and code
md5sum "$V1" "$(R $E/net_g_latest.pth)" "$(R $E/net_extractor_latest.pth)" options/sev10d/stage2_cdd_restormer_enctap.yml \
  scripts/evaluate_cdd11_full.py basicsr/archs/{restormer,feature_tap_restormer,severity_conditioned_full_restormer,severity_conditioned_map_restormer,decoder_tap_severity_head,severity_conditioned_full_nafnet,frozen_feature_conditioned_nafnet}_arch.py \
  basicsr/utils/severity_full_analysis.py basicsr/metrics/psnr_ssim.py scripts/sev10d/cache_conditions.py
# 2. evaluation flags and checkpoint of both JSONs
python -c "import json,sys; [print(p, json.load(open(p))['ckpt'], json.load(open(p))['flags']) for p in sys.argv[1:]]" \
  $EV/v1_c256b16_100k.json $EV/v2_c256b16_fft05_100k.json
# 3. test set: per-setting counts and one md5 over all file contents
python - <<'EOF'
import hashlib, collections
from basicsr.utils.severity_full_analysis import cdd11_test_records
from sev10d.pack import remap
rec = cdd11_test_records(); print(len(rec), dict(collections.Counter(r["setting"] for r in rec)))
h = hashlib.md5()
for p in sorted({r["lq_path"] for r in rec} | {r["gt_path"] for r in rec}):
    h.update(p.split("/test/")[1].encode()); h.update(hashlib.md5(open(remap(p), "rb").read()).digest())
print("test-set content md5:", h.hexdigest())
EOF
# 4. environment (on the GPU that ran the evaluation)
python -c "import torch,numpy,cv2; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.get_device_name(0), numpy.__version__, cv2.__version__, torch.backends.cudnn.allow_tf32)"
git rev-parse --short HEAD; git status --short basicsr scripts options/sev10d
# 5. analyzer fingerprint on 3 fixed test images (GPU), and live analyzer vs the cache V1/V2 trained with
PYTHONPATH=$PWD:$PWD/scripts:$PWD/scripts/sev10d python - <<'EOF'
import json, torch
from basicsr.utils.severity_full_analysis import read_rgb_tensor
from cache_conditions import AnalysisCopy
from sev10d.pack import remap
E = '/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models'
m = AnalysisCopy('options/sev10d/stage2_cdd_restormer_enctap.yml', E + '/net_g_latest.pth', E + '/net_extractor_latest.pth').cuda()
cache = {json.loads(l)['id']: json.loads(l)['logits'] for l in open(remap(
    '/scratch/p26cs0003/krish/sev10d_v1/stage3_cdd11_restormer_enctap_logits/manifests/test_full.jsonl'))}
for i in ['test/haze_rain/00002.png', 'test/low_rain/00002.png', 'test/snow/00002.png']:
    mp, lg = m(read_rgb_tensor('/scratch/p26cs0003/krish/datasets/CDD11/test/' + i.split('/', 1)[1])[None].cuda())
    pres = (1 - lg.float().softmax(-1)[:, 0]).cpu()
    print(i, [round(v, 4) for v in pres[:4].tolist()], round(mp.float().sum().item(), 1),
          round((lg.float().cpu() - torch.tensor(cache[i])).abs().max().item(), 5))
EOF
# 6. per image, old-cluster V1 vs new-server V1: copy the old cluster's sevdcpt/eval/v1_c256b16_100k.json here as
#    $EV/v1_c256b16_100k_oldcluster.json, then
python scripts/paired_compare.py $EV/v1_c256b16_100k.json $EV/v1_c256b16_100k_oldcluster.json
# 7. same-server repeatability: 3 images per setting, compared image by image with the full run
python scripts/evaluate_cdd11_full.py --mode full --backbone restormer --num_types 10 \
  --analysis_config options/sev10d/stage2_cdd_restormer_enctap.yml --generator $E/net_g_latest.pth \
  --extractor $E/net_extractor_latest.pth --out_dir /tmp/xcheck --map --ckpt "$V1" --tag v1_100k_recheck --limit_per_setting 3
python - <<EOF
import json
def load(p):
    x = json.load(open(p))["per_image"]; return {r["id"]: r for r in x} if isinstance(x, list) else x
A, B = load("$EV/v1_c256b16_100k.json"), load("/tmp/xcheck/v1_100k_recheck.json")
d = [abs(A[k]["psnr"] - B[k]["psnr"]) for k in B]; print(len(d), round(max(d), 5), round(sum(d) / len(d), 5))
EOF
```

Old-cluster values (2026-12-10):

| Check | Old-cluster value |
|---|---|
| 1. V1 `net_g_100000.pth` | `65d2e2abe9570bfb860a671c1346fdcb` |
| 1. Stage 2 EncTap `net_g_latest.pth` / `net_extractor_latest.pth` | `a230751a7839224f15ca952478d426af` / `913127c33daa033be64c7cb31af0829b` |
| 1. `stage2_cdd_restormer_enctap.yml` | `5dcdf1f953449cc7b63ed3bf97a50e3f` |
| 1. `evaluate_cdd11_full.py` | `4e479b577e3bea8f5644d62df22f5be6` |
| 1. `restormer_arch.py` / `feature_tap_restormer_arch.py` | `beba599bee40f6e738d77feafd9af763` / `82694693066649fde903809ac3ae4ca0` |
| 1. `severity_conditioned_full_restormer_arch.py` / `severity_conditioned_map_restormer_arch.py` | `106b41735c75cd28834d4eb67aba69f9` / `a7d77ebf911b7bc83a6adf03c433b422` |
| 1. `decoder_tap_severity_head_arch.py` / `severity_conditioned_full_nafnet_arch.py` | `d27d7d71dd9423cafcff6193ca194daa` / `a9801089fedf7d72da3491f7f0ff4177` |
| 1. `frozen_feature_conditioned_nafnet_arch.py` / `severity_full_analysis.py` | `8077aff11624ad9efe98a5acd00917df` / `d1f0ed6b5a7ac83232f7496ccb0e8b2f` |
| 1. `psnr_ssim.py` / `cache_conditions.py` | `8eb67d04e4c424fb4a2e2e910a3458da` / `8247b54ff7f1dd1d6c7c32ce9e16f4aa` |
| 2. flags | `analysis_config options/sev10d/stage2_cdd_restormer_enctap.yml`, `map True`, `map_mode full`, `tile 0`, all others off |
| 3. test set | 2200 rows, 200 per setting; content md5 `6dd641c13dc97c36d1b92e64825e8b67` |
| 4. environment | A6000: torch 2.1.2+cu118, cuDNN 8700, numpy 1.25.0, cv2 4.8.0, cuDNN TF32 on (Blackwell: torch 2.11.0+cu128) |
| 5. presence low/haze/rain/snow, map sum, max live−cache | haze_rain/00002: [0.1487, 0.9998, 0.9981, 0.0001], −1176219.8, 0.00048 |
|  | low_rain/00002: [0.9999, 0.0012, 1.0, 0.0], −1174076.2, 0.00043 |
|  | snow/00002: [0.268, 0.0019, 0.0, 0.9999], −1513939.0, 0.00082 |
| 6. per-image V1 difference between servers | should be about 0.00 dB with a CI around ±0.001 if everything matches |
| 7. repeatability (33 images) | max 0.0045 dB, mean 0.0008 dB |

Reading the result:
- **Check 1 or 3 differs:** that input explains the gap. Re-evaluate V1 and V2 on the new server with the old-cluster
  files.
- **Check 5 differs** (presence values off by more than about 0.001, or live−cache above about 0.01): the new
  server's analyzer or cache is not the one V1 trained with.
- **Check 2 differs:** rerun the evaluation with the flags above.
- **Everything matches but check 6 does not:** the cause is the environment (check 4).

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

## Arm PH = V3-new + per-pixel photometric maps (`restormer_s1_enctap_map_c256b16_fft05_cutmix_newanalyzer_photometric_500k.yml`)

(Named PH, not P: P1/P2 are the colour-head / scale-matched arms of the signal ablation.)

- What changes: `SeverityConditionedPhotometricRestormer`
  (`basicsr/archs/severity_conditioned_photometric_restormer_arch.py`) computes two maps from the restorer's input:
  illumination L (15x15 box mean of max RGB) and SNR (log10 local mean / local mean abs deviation, 5x5). They go
  EARLY (zero-init conv added to the patch embedding, so every encoder level sees them) and LATE (zero-init per-pixel
  FiLM at encoder skip 1, decoder level 1 and refinement, added to the global + map FiLM). 18.5k parameters.
- Gap it targets: the 8x8-cell, 4-bin map cannot express per-pixel darkness or noise, nor the dark x noise
  interaction (noise relatively stronger in dark regions); the encoder got no condition. Closed-form, local maps:
  no labels, no cache, no crop / full-image mismatch, dataset-independent (LOL, unseen noise levels).
- Everything else = V3-new: CutMix Stage 2 analyzer and its cache, old EncTap Stage 2 init, crop 256, effective
  batch 16 (8 x 2 on the A100), FFT 0.5, CutMix, 750k cosine stopped at 500k. PH - V3-new = the photometric maps.
- CPU checks (2026-12-12, old cluster): identical output to `SeverityConditionedMapRestormer` at init (max |diff| 0.0,
  also on an odd size); gradients reach `photo_embed` and all three `photo_film` heads; all `photo_*` parameters
  in the condition parameter group. Map ranges on CDD-11 test images: L mean clear 0.66 / low 0.44 / low_haze 0.59
  (airlight lifts L: the haze map is still needed); SNR mean clear 0.67 / low 0.40.

### What the new server needs

1. Code (git pull): the arch file above, `basicsr/models/severity_full_finetune_model.py` ("photo_" condition
   prefix), `scripts/evaluate_cdd11_full.py` (`--photometric`, `--photo_mode`), this config and the V3-new config.
2. Weights: old EncTap Stage 2 `net_g_latest.pth` (init; already there from V1-V3) and the CutMix Stage 2
   `net_g_latest.pth` / `net_extractor_latest.pth` (`Sev10D_Stage2_CDD_Restormer_EncTap_CutMix/models`; md5 6f5aa3a2... /
   2c78f28d..., for evaluation).
3. The CutMix-analyzer logits cache `sev10d_v1/stage3_cdd11_restormer_enctap_cutmix_logits` (13013 / 220 / 2200
   rows, 10.6 GiB, sharded): copy it (manifests hold canonical paths; SEV10D_REMAP applies), or regenerate it there
   with `scripts/sev10d/cache_logits.py --config options/sev10d/stage2_cdd_restormer_enctap_cutmix.yml` and the
   CutMix Stage 2 weights (not byte-identical, ~1e-3).

### Run

```bash
D=options/cdd_experiments/sev10d_crop256; C=$D/restormer_s1_enctap_map_c256b16_fft05_cutmix_newanalyzer_photometric_500k.yml
CUDA_VISIBLE_DEVICES=0 SMOKE_ITERS=200 CONFIG=$C bash slurm/sev10d/train.sh       # memory at 8 x 2, losses ~ V3-new's
CUDA_VISIBLE_DEVICES=0 SEV10D_PORT=29679 CONFIG=$C nohup bash slurm/sev10d/train.sh > logs/ph_photometric.out 2>&1 &
```

### Evaluate at 100k (paired with V3-new at 100k: run V3-new's eval with the same analyzer flags first)

```bash
E2=/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap_CutMix/models
X=/scratch/p26cs0003/krish/sevdcpt/experiments
NEW="--mode full --backbone restormer --num_types 10 --analysis_config options/sev10d/stage2_cdd_restormer_enctap_cutmix.yml \
  --generator $E2/net_g_latest.pth --extractor $E2/net_extractor_latest.pth --out_dir /scratch/p26cs0003/krish/sevdcpt/eval --map"
P=$X/SevFull_PlanB_Restormer_S1_EncTapMap_C256B16_FFT05_CutMix_NewAnalyzer_Photometric_500k/models/net_g_100000.pth
python scripts/evaluate_cdd11_full.py $NEW --photometric --ckpt $P --tag ph_photometric_100k --error_bands
python scripts/evaluate_cdd11_full.py $NEW --photometric --photo_mode flat --ckpt $P --tag ph_photometric_100k_photoflat
python scripts/paired_compare.py ph_photometric_100k v3new_a2_100k            # PH effect (target: low / low+X settings)
python scripts/paired_compare.py ph_photometric_100k ph_photometric_100k_photoflat   # does it use the per-pixel layout?
```

Accept: paired 95% CI above 0; low and low+X settings up by more than ~0.17 dB (run-to-run noise); no single
setting worse by more than 0.17; high-band error share of the low-light settings down in `error_bands`.

#### Brightness bands: where in brightness PH should help (`--brightness_bands`)

Each test image's pixels are split into its darkest / midtone / brightest third by the DEGRADED INPUT's local
illumination (PH's own L map: 15 x 15 box mean of max RGB), by rank. The split depends on the test image only, so
every model is scored on the same pixels and the band metrics pair per image. Per band: PSNR (`psnr_dark`,
`psnr_midtone`, `psnr_bright`), mean L of the band, and the share of the band's error at periods < 8 px (the
`error_bands` high band, so noise / texture in the dark third is visible). Bands are computed from the original
input also for `--passes 2`. Existing results have no band fields: re-run both arms with the flag.

```bash
python scripts/evaluate_cdd11_full.py $NEW --photometric --ckpt $P --tag ph_photometric_100k_bb --error_bands --brightness_bands
python scripts/evaluate_cdd11_full.py $NEW --ckpt <V3-new net_g_100000.pth> --tag v3new_a2_100k_bb --error_bands --brightness_bands
for m in psnr_dark psnr_midtone psnr_bright; do python scripts/paired_compare.py ph_photometric_100k_bb v3new_a2_100k_bb $m; done
```

PH is supported here if the dark-third gain on low / low+X is larger than the bright-third gain (paired CI above 0)
and the dark third's high-frequency error share goes down. CPU checks (2026-12-14): the three thirds' MSE average
to the whole-image MSE and their high-band parts to `error_bands`' high band (both to 1e-15); an error placed only
on dark pixels appears only in `psnr_dark`; white noise is ~95% high band and a smooth ramp ~0-1% in every band.

## Arm F = V3-new + local phase-aware high-band FFT loss (`restormer_s1_enctap_map_c256b16_fft05_cutmix_newanalyzer_localfft_500k.yml`)

- What changes: loss only. `fft_local_highband_l1` in `basicsr/models/severity_full_finetune_model.py` (switched on by
  `train.fft_local_weight > 0`; default 0, so every other config is unchanged): mean |FFT| of Hann-windowed 32 x 32
  tiles of the error (stride 16, reflect pad 16), over the bins with radius >= 1/8 cycle/px. The model, the analyzer,
  the cache and the eval flags are V3-new's.
- Gap it targets: the global amplitude loss has no phase and no locality, so it cannot penalise noise or texture in
  the wrong place. The 'high' band (periods < 8 px) holds 61-79 % of V1 500k's error on the low-light settings.
- Why 32 px: the FFT of a P-px tile resolves frequency in steps of 1/P. With the Hann window (~2-bin smear) the 1/8
  cutoff needs P >= 32; at P = 8 every non-DC bin is 'high' and the term collapses into a mean-removed pixel L1. The
  noise level changes at object scale (brightening gain follows scene brightness), so 32 px is local enough.
- CPU checks (2026-12-13, old cluster):
  - loss 0 and finite gradient for identical images; float64 gradcheck passes; bf16 output gives an fp32 loss;
    odd sizes work; inputs smaller than the patch raise.
  - Hann windows at 50 % overlap sum to 1 over every crop pixel (min 1.000000).
  - band selectivity at equal error RMS: dc offset and ramp 0.00000, period 64 0.00002, period 16 0.00005,
    period 4 0.00096, white noise 0.00661. Without the window the ramp leaks 0.00016 into the high band.
  - texture placed 9 / 13 px off: global amplitude loss 2e-9 (blind), arm F 0.0093.
  - two real-data training steps with the model class: weight 0 gives exactly V3-new's l_total; weight > 0 logs
    `l_fft_local`, outputs finite and different.
- Weight 1.0, measured on 40 real 256 crops (seeded, 21 low-light): gradient-norm ratio arm F / L1 = 0.377-0.380 at
  the Stage 2 init, V3-new 100k and V3-new 400k (constant, as for L1-type losses); amplitude term 1.004 (so 0.5 ->
  0.50x). Cosine with the L1 gradient +0.15 (init) to +0.46 (400k, low-light). Loss ratio l_fft_local / l_pix:
  0.10 (init), 0.25 (100k), 0.31 (400k); larger on low-light crops (0.36 at 400k) than others (0.21).

### Run (old cluster, Blackwell; same submission as V3-new)

```bash
C=options/cdd_experiments/sev10d_crop256/restormer_s1_enctap_map_c256b16_fft05_cutmix_newanalyzer_localfft_500k.yml
# smoke (200 updates, *_smoke dir): memory at 16 x 1 (the term adds a few hundred MB) and l_fft_local in the log
sbatch --job-name=f_smoke --partition=large --qos=phd --nodelist=cn07 --cpus-per-task=12 --mem=64G --time=0-02:00:00 \
  --export=ALL,CONFIG=$C,MIN_GPU_MEM_GB=90,SMOKE_ITERS=200 slurm/sev10d/train.sh
sbatch --job-name=armF_localfft --partition=large --qos=phd --nodelist=cn07 --cpus-per-task=12 --mem=64G \
  --time=5-18:00:00 --export=ALL,CONFIG=$C,MIN_GPU_MEM_GB=90 slurm/sev10d/train.sh
```

On cn07 a separate smoke job releases the Blackwell when it ends, and a new job gets the lowest free GPU index
(an A6000 if one is free: the 90 GB guard then exits at once). So when a Blackwell is the only free GPU, prefer the
full run directly and treat its first ~1k updates as the smoke test (memory, s/update ~0.8, l_fft_local / l_pix
~0.1). Out of memory at 16: `batch_size_per_gpu: 8`, `accumulation_steps: 2` (exact). Resume: `AUTO_RESUME=1`.

### Evaluate at 100k (paired with V3-new at 100k, same analyzer flags; `$NEW` as in the Arm PH section)

```bash
F=$X/SevFull_PlanB_Restormer_S1_EncTapMap_C256B16_FFT05_CutMix_NewAnalyzer_LocalFFT_500k/models/net_g_100000.pth
python scripts/evaluate_cdd11_full.py $NEW --ckpt $F --tag armF_localfft_100k --error_bands
python scripts/paired_compare.py armF_localfft_100k v3new_a2_100k
```

Accept: paired 95% CI above 0; low and low+X settings up by more than ~0.17 dB; no single setting worse by more
than 0.17; the high-band share of the low-light error (`error_bands`) down vs V3-new.

## Arm F+PH = first draft of the full method (`restormer_s1_enctap_map_c256b16_fft05_cutmix_newanalyzer_localfft_photometric_500k.yml`)

- What it is: V3-new + Arm F's local high-band FFT loss + Arm PH's illumination / SNR maps. The config is PH's with
  F's three loss keys (`fft_local_weight 1.0`, `fft_local_patch 32`, `fft_local_cutoff 0.125`) and its own name / root /
  port (29684). No new code: the loss is in `SeverityFullFinetuneModel` (any network) and the maps are computed from
  the input inside `SeverityConditionedPhotometricRestormer.forward`.
- Same init (old EncTap Stage 2 net_g), analyzer + cache (CutMix Stage 2), schedule (750k cosine, stopped at 500k),
  batch 8 x 2 (= 16 x 1), seed. At matched iterations: F+PH - F = maps on top of the loss; F+PH - PH = loss on top
  of the maps; F+PH - V3-new = both.
- CPU check (2026-12-16, old cluster): built from this config with the Stage 2 init (53 missing keys = the zero-init
  condition and photometric layers, as PH), forward + L1 + 0.5 amplitude + 1.0 local FFT, backward: all losses and
  gradients finite, the photometric layers get gradients.
- New server needs (git pull): `basicsr/models/severity_full_finetune_model.py` (Arm F loss) and this config; the rest is
  PH's list above (arch, CutMix Stage 2 weights, CutMix logits cache).

### Run

```bash
C=options/cdd_experiments/sev10d_crop256/restormer_s1_enctap_map_c256b16_fft05_cutmix_newanalyzer_localfft_photometric_500k.yml
# New server (A100 80 GB, 8 x 2 as in the config):
CUDA_VISIBLE_DEVICES=0 SMOKE_ITERS=200 CONFIG=$C bash slurm/sev10d/train.sh          # memory; l_fft_local / l_pix ~0.1
CUDA_VISIBLE_DEVICES=0 SEV10D_PORT=29684 CONFIG=$C nohup bash slurm/sev10d/train.sh > logs/armFPH.out 2>&1 &
# Old cluster (Blackwell; 8 x 2 also fits there and is exact, or set batch 16 / accumulation 1 for speed):
sbatch --job-name=armFPH --partition=large --qos=phd --nodelist=cn07 --cpus-per-task=12 --mem=64G \
  --time=5-18:00:00 --export=ALL,CONFIG=$C,MIN_GPU_MEM_GB=90,SEV10D_PORT=29684 slurm/sev10d/train.sh
```

Resume after a stop: `AUTO_RESUME=1`. To continue to 750k later: `total_iter: 750000` and resume (same cosine).

### Evaluate (100k first, then 500k; `$NEW` / `$X` as in the Arm PH section)

```bash
FP=$X/SevFull_PlanB_Restormer_S1_EncTapMap_C256B16_FFT05_CutMix_NewAnalyzer_LocalFFT_Photometric_500k/models/net_g_100000.pth
python scripts/evaluate_cdd11_full.py $NEW --photometric --ckpt $FP --tag armFPH_100k --error_bands --brightness_bands
python scripts/paired_compare.py armFPH_100k armF_localfft_100k        # maps on top of the loss
python scripts/paired_compare.py armFPH_100k ph_photometric_100k       # loss on top of the maps
python scripts/paired_compare.py armFPH_100k v3new_a2_100k             # both
```

Pairing across servers: per-image JSONs pair only if the test images are identical (check md5s; see the
cross-server checks above). Take F+PH as the final recipe only if it beats F with a paired CI above 0; otherwise PH
stays an appendix variant.

## F+PH ablation arms: one component changed at a time (100k each; plan in `reports/F+PH component ablation plan.md`)

Base = Arm F+PH (`..._localfft_photometric_500k.yml`); its `net_g_100000` is the anchor every arm pairs with. Each
arm config (`restormer_fph_abl_<arm>_100k.yml`) is a text copy with ONE change, `total_iter: 100000` (same 750k
cosine), its own name / root / port. Same init, seed, batch 8 x 2 (crop128: 32 x 2), data, schedule.

| Component | Arm | Change | Port | Eval flags beyond F+PH's (`--photometric --map`, CutMix analyzer) | Existing runs used |
|---|---|---|---|---|---|
| 1 severity | `nocond` | `condition_mode: none` | 29693 | `--no_condition` | — |
| 1 severity | `typevec` | type-only collapse + no map | 29694 | `--type_only --map_mode none` | — |
| 1 severity | `sevvec` | no map (type + severity vector) | 29695 | `--map_mode none` | F+PH = + dense map |
| 2 crop | `crop128` | `gt_size 128`, batch 32 x 2 (same pixels / update) | 29696 | — | F+PH = 256 |
| 3 frequency | `fftoff` | `fft_loss_weight 0`, `fft_local_weight 0` | 29697 | — | Arm PH = + amplitude; F+PH = + local |
| 4 CutMix | `nocutmix` | old analyzer cache, `cutmix_prob 0` | 29698 | OLD analyzer (below) | — |
| 4 CutMix | `cutmixs3` | old analyzer cache, Stage 3 CutMix kept | 29699 | OLD analyzer (below) | F+PH = Stage 2 + 3 |
| 5 L / SNR | — | — | — | — | Arm F = off; F+PH = on |

- Code: `train.condition_collapse: type_only` (`collapse_severity` in `basicsr/models/severity_full_finetune_model.py`:
  each type's bins -> [p_absent, (1 - p_absent) / 3 x 3], exact in log space, after CutMix mixing) and
  `train.drop_map: true` (map logits not passed). Both default off. `nocond` / `typevec` / `sevvec` set
  `find_unused_parameters: true` (unused condition / map modules). PH's L / SNR FiLM is applied in every arm.
- OLD analyzer (for `nocutmix`, `cutmixs3`): cache `sev10d_v1/stage3_cdd11_restormer_enctap_logits`; eval
  `--analysis_config options/sev10d/stage2_cdd_restormer_enctap.yml` with `Sev10D_Stage2_CDD_Restormer_EncTap/models`.
- CPU checks (2026-12-18): every arm config builds its dataset (13,013 rows) and network and runs a forward; crops
  128 / 256 with 16 / 32 map cells; `typevec` severity bins equal, `typevec` / `sevvec` pass no map, `nocond`
  condition_mode none, `fftoff` both weights 0, CutMix arms on the old cache with prob 0 / 0.5. Code paths of the
  collapse / drop (training `feed_data`) and of `--type_only` / `--no_condition` / `--map_mode none` (eval, one real
  image end to end) were checked 2026-12-17.
- crop128 reads 64 crops per update (4x the image loads): watch `time (data)` in the log; raise
  `num_worker_per_gpu` if it exceeds ~0.1 s.

### Run (one arm per GPU; any GPU >= 80 GB)

```bash
D=options/cdd_experiments/sev10d_crop256
a=nocond; p=29693     # typevec 29694, sevvec 29695, crop128 29696, fftoff 29697, nocutmix 29698, cutmixs3 29699
CUDA_VISIBLE_DEVICES=0 SEV10D_PORT=$p CONFIG=$D/restormer_fph_abl_${a}_100k.yml nohup bash slurm/sev10d/train.sh > logs/fph_abl_$a.out 2>&1 &
```

Resume: `AUTO_RESUME=1`. Old cluster: the Blackwell chain `bw_idx2` runs `cutmixs3`, `fftoff`, `crop128`.

### Continue nocond from 100k to 500k (no-analyzer control at the full budget)

`restormer_fph_abl_nocond_to500k.yml` = the nocond arm with `total_iter: 500000` (same folder, same 750k cosine), so
F+PH 500k - nocond 500k = the analyzer condition at the full budget. The script waits for the 100k run to end, checks
`100000.state`, then resumes; it refuses to run if that state is missing (a plain start would restart from 0).
Start it any time, on the GPU nocond uses, with the training environment active and `SEV10D_REMAP` exported.
Needs about 7 GB (16 more checkpoints + states). At 1.09 s/it: 400k iterations = about 5 days.

```bash
cat > ~/nocond_500k.sh <<'EOF'
set -u
ROOT=$(python -c "import sys; sys.path.insert(0, '.'); from sev10d.pack import remap; print(remap('/scratch/p26cs0003/krish/sevdcpt/experiments'))")
E=$ROOT/SevFull_PlanB_Restormer_S1_EncTapMap_C256B16_FFT05_CutMix_NewAnalyzer_LocalFFT_Photometric_Abl_nocond_100k
echo "experiment: $E"
while pgrep -u "$USER" -f "severity_train.py -opt [^ ]*fph_abl_nocond" > /dev/null; do sleep 60; done
for i in 100000; do [[ -f $E/training_states/$i.state && -f $E/models/net_g_$i.pth ]] || { echo "STOP: no $i state / weights in $E"; exit 1; }; done
echo "$(date) resuming nocond"
AUTO_RESUME=1 SEV10D_PORT=29693 CONFIG=options/cdd_experiments/sev10d_crop256/restormer_fph_abl_nocond_to500k.yml bash slurm/sev10d/train.sh
EOF
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup bash ~/nocond_500k.sh > logs/fph_abl_nocond_to500k.out 2>&1 &
```

Check after it resumes: `grep -E "Resuming|Start training" logs/fph_abl_nocond_to500k.out` must say `iter: 100000`. If the run
stops later, start the same script again: it continues from the latest state.

Evaluate (`$B`, `$NEWA`, `$FPH` from the next section):

```bash
python scripts/evaluate_cdd11_full.py $B $NEWA --no_condition --ckpt ${FPH}_Abl_nocond_100k/models/net_g_500000.pth --tag fph_abl_nocond_500k
python scripts/evaluate_cdd11_full.py $B $NEWA --ckpt ${FPH}_500k/models/net_g_500000.pth --tag fph_500k
python scripts/paired_compare.py fph_500k fph_abl_nocond_500k
```

### Evaluate (full CDD-11 test, paired with the F+PH 100k anchor)

```bash
E2=/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap_CutMix/models
E1=/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models
X=/scratch/p26cs0003/krish/sevdcpt/experiments; FPH=$X/SevFull_PlanB_Restormer_S1_EncTapMap_C256B16_FFT05_CutMix_NewAnalyzer_LocalFFT_Photometric
B="--mode full --backbone restormer --num_types 10 --out_dir /scratch/p26cs0003/krish/sevdcpt/eval --map --photometric --error_bands --brightness_bands"
NEWA="--analysis_config options/sev10d/stage2_cdd_restormer_enctap_cutmix.yml --generator $E2/net_g_latest.pth --extractor $E2/net_extractor_latest.pth"
OLDA="--analysis_config options/sev10d/stage2_cdd_restormer_enctap.yml --generator $E1/net_g_latest.pth --extractor $E1/net_extractor_latest.pth"
python scripts/evaluate_cdd11_full.py $B $NEWA --ckpt ${FPH}_500k/models/net_g_100000.pth --tag fph_100k                       # anchor
python scripts/evaluate_cdd11_full.py $B $NEWA --no_condition            --ckpt ${FPH}_Abl_nocond_100k/models/net_g_100000.pth   --tag fph_abl_nocond_100k
python scripts/evaluate_cdd11_full.py $B $NEWA --type_only --map_mode none --ckpt ${FPH}_Abl_typevec_100k/models/net_g_100000.pth --tag fph_abl_typevec_100k
python scripts/evaluate_cdd11_full.py $B $NEWA --map_mode none           --ckpt ${FPH}_Abl_sevvec_100k/models/net_g_100000.pth   --tag fph_abl_sevvec_100k
python scripts/evaluate_cdd11_full.py $B $NEWA --ckpt ${FPH}_Abl_crop128_100k/models/net_g_100000.pth  --tag fph_abl_crop128_100k
python scripts/evaluate_cdd11_full.py $B $NEWA --ckpt ${FPH}_Abl_fftoff_100k/models/net_g_100000.pth   --tag fph_abl_fftoff_100k
python scripts/evaluate_cdd11_full.py $B $OLDA --ckpt ${FPH}_Abl_nocutmix_100k/models/net_g_100000.pth --tag fph_abl_nocutmix_100k
python scripts/evaluate_cdd11_full.py $B $OLDA --ckpt ${FPH}_Abl_cutmixs3_100k/models/net_g_100000.pth --tag fph_abl_cutmixs3_100k
for a in nocond typevec sevvec crop128 fftoff nocutmix cutmixs3; do python scripts/paired_compare.py fph_100k fph_abl_${a}_100k; done
```

The component-specific probe sets (severity sweep, two-severity composites, illumination deciles, ...) are in the
plan; this block is the common CDD-11 part.

## Arm R-head: analyzer head trained through the frozen V3-new 500k restorer (`rhead_v3new500k_50k.yml`)

- What it is: the restoration loss (L1 + 0.5 FFT amplitude) now reaches the analyzer's head. The restorer (V3-new
  500k, EMA weights) and the analyzer trunk are frozen; a trainable copy of the Stage 2 head (levels 2-3, fc, map
  head) runs live on the full image, as at test time. Type presence is copied exactly from the frozen head; severity
  and its map are trainable for the types present, anchored by 0.01 x KL(routed || frozen). 4 full images x 4
  cell-aligned 256 crops per step (16 crops, as V3-new's batch), same-scene CutMix pasted into the full image.
  50k steps, AdamW 1e-4, cosine to 1e-6, warmup 1k. R-head - V3-new 500k (paired) = restoration-aware severity only.
- Code: `basicsr/models/severity_rhead_model.py`, `basicsr/data/severity_rhead_dataset.py`; eval `--rhead`.
- Timing (job 50477, A6000, 4 x 4, `restorer_chunk 8`): 3.32 s/step (trunk 0.96, heads 0.25, restorer 2.07, data
  0.01), peak 36.1 GB; ~46 h for 50k. Memory ~= 4.1 GB + ~4 GB per crop in a restorer chunk, so the config's
  `restorer_chunk: 16` (one restorer pass per step) needs ~68 GB: A100 80 GB / Blackwell. On a 48 GB GPU set 8.
  16 images x 1 crop runs out of memory at 48 GB and costs 4x the analyzer: keep 4 x 4.
- Watch in the log: `drift_sev` (mean |severity change| on present types) and `drift_map_presence` (should stay
  ~0). At 200 warm-up steps: drift_sev 0.02, presence 0.004, kl_img 1.6e-3. If drift_sev passes ~0.2 by the 10k
  validation, the head no longer means what its labels mean: rerun with `anchor_kl_weight: 0.1`.
- New server needs: this config, the two code files (git pull), V3-new `net_g_500000.pth` (md5 8e946af1...,
  214.5 MB: `.../SevFull_PlanB_Restormer_S1_EncTapMap_C256B16_FFT05_CutMix_NewAnalyzer_500k/models/`), the CutMix Stage 2
  generator / extractor and the CutMix logits cache (only `manifests/train_full.jsonl` and `monitor.jsonl` are read:
  image paths; the cached logits are not used).

### Run (new server, A100 80 GB)

```bash
C=options/cdd_experiments/sev10d_crop256/rhead_v3new500k_50k.yml
CUDA_VISIBLE_DEVICES=0 SMOKE_ITERS=100 CONFIG=$C bash slurm/sev10d/train.sh    # watch nvidia-smi: expect ~68 GB
CUDA_VISIBLE_DEVICES=0 SEV10D_PORT=29682 CONFIG=$C nohup bash slurm/sev10d/train.sh > logs/rhead.out 2>&1 &
```

Out of memory at chunk 16: set `restorer_chunk: 8` (same gradient, about 5 % slower). Resume: `AUTO_RESUME=1`.

### Evaluate (paired with V3-new 500k, same analyzer flags; `$NEW` / `$X` as in the Arm PH section)

```bash
R=$X/SevFull_RHead_V3new500k_50k/models/net_rhead_50000.pth
V=$X/SevFull_PlanB_Restormer_S1_EncTapMap_C256B16_FFT05_CutMix_NewAnalyzer_500k/models/net_g_500000.pth
python scripts/evaluate_cdd11_full.py $NEW --ckpt $V --rhead $R --tag rhead_v3new500k_50k --error_bands
python scripts/paired_compare.py rhead_v3new500k_50k v3new_a2_500k      # run V3-new 500k with $NEW first if missing
```

## Zero-shot real haze: Dense-Haze, NH-HAZE, O-HAZE (500k checkpoints)

CDD-11 haze is a smooth synthetic overlay (a 32 px oracle gain/offset fit of the hazy input already gives 44 dB), so
39.6 dB there says little about real haze. These three NTIRE sets are real haze from a haze machine, captured with
the same camera with and without haze. None of our models has seen them: this is a zero-shot test.

| Set | Pairs | Size | Evaluated at |
|---|---|---|---|
| Dense-Haze (NTIRE 2019) | 55 | 1600x1200 | full resolution |
| NH-HAZE (NTIRE 2020, non-homogeneous) | 55 | 1600x1200 | full resolution |
| O-HAZE (NTIRE 2018) | 45 | 2596x3242 to 5456x3632 | hazy and GT resized (INTER_AREA) to long side 1600 |

O-HAZE is resized because `--tile` is not supported with `--map`, and up to 20 MP does not fit in GPU memory.

### 1. Data and manifest (run once; set ROOT to where the data should live)

```bash
ROOT=/scratch/p26cs0003/krish/datasets/standard/test/real_haze     # new server: your own dataset folder
mkdir -p $ROOT/_zips && cd $ROOT/_zips
curl -sSLO https://data.vision.ee.ethz.ch/cvl/ntire18/o-haze/O-HAZE.zip                         # 573 MB
curl -sSLO https://data.vision.ee.ethz.ch/cvl/ntire19/dense-haze/files/Dense_Haze_NTIRE19.zip   # 245 MB
curl -sSLO https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/files/NH-HAZE.zip                 # 331 MB
cd $ROOT && for z in _zips/*.zip; do n=$(basename $z .zip); mkdir -p $n && unzip -q -o $z -d $n; done
mv "O-HAZE/# O-HAZY NTIRE 2018" O-HAZE/O-HAZE && rm -rf _zips
cd -   # back to the repo
python - "$ROOT" <<'PY'
import glob, json, os, re, sys, cv2
R = sys.argv[1]; rows = []
for f in sorted(glob.glob(R + "/Dense_Haze_NTIRE19/hazy/*_hazy.png")):
    i = os.path.basename(f).split("_")[0]
    rows.append(dict(id=f"dense_{i}", setting="dense_haze", lq_path=f, gt_path=f"{R}/Dense_Haze_NTIRE19/GT/{i}_GT.png"))
for f in sorted(glob.glob(R + "/NH-HAZE/NH-HAZE/*_hazy.png")):
    i = os.path.basename(f).split("_")[0]
    rows.append(dict(id=f"nh_{i}", setting="nh_haze", lq_path=f, gt_path=f"{R}/NH-HAZE/NH-HAZE/{i}_GT.png"))
out = R + "/O-HAZE/O-HAZE_long1600"; os.makedirs(out + "/hazy", exist_ok=True); os.makedirs(out + "/GT", exist_ok=True)
gts = {re.match(r"(\d+)_", os.path.basename(g)).group(1): g for g in glob.glob(R + "/O-HAZE/O-HAZE/GT/*")}
for f in sorted(glob.glob(R + "/O-HAZE/O-HAZE/hazy/*")):
    i = re.match(r"(\d+)_", os.path.basename(f)).group(1)
    x, g = cv2.imread(f), cv2.imread(gts[i]); assert x.shape == g.shape, f
    s = 1600 / max(x.shape[:2]); size = (round(x.shape[1] * s), round(x.shape[0] * s))
    lq, gt = f"{out}/hazy/{i}_hazy.png", f"{out}/GT/{i}_GT.png"
    cv2.imwrite(lq, cv2.resize(x, size, interpolation=cv2.INTER_AREA)); cv2.imwrite(gt, cv2.resize(g, size, interpolation=cv2.INTER_AREA))
    rows.append(dict(id=f"ohaze_{i}", setting="o_haze", lq_path=lq, gt_path=gt))
assert len(rows) == 155 and all(os.path.exists(r["lq_path"]) and os.path.exists(r["gt_path"]) for r in rows)
open(R + "/real_haze_all.jsonl", "w").writelines(json.dumps(r) + "\n" for r in rows)
print("155 rows ->", R + "/real_haze_all.jsonl")
PY
```

### 2. Evaluate (each model with its own analyzer, as on CDD-11)

```bash
M=$ROOT/real_haze_all.jsonl
X=/scratch/p26cs0003/krish/sevdcpt/experiments; S2=/scratch/p26cs0003/krish/experiments
E=$S2/Sev10D_Stage2_CDD_Restormer_EncTap/models; E2=$S2/Sev10D_Stage2_CDD_Restormer_EncTap_CutMix/models
OUT="--out_dir /scratch/p26cs0003/krish/sevdcpt/eval --map --error_bands --manifest $M"
python scripts/evaluate_cdd11_full.py --mode full --backbone restormer --num_types 10 \
  --analysis_config options/sev10d/stage2_cdd_restormer_enctap_cutmix.yml --generator $E2/net_g_latest.pth --extractor $E2/net_extractor_latest.pth $OUT \
  --ckpt $X/SevFull_PlanB_Restormer_S1_EncTapMap_C256B16_FFT05_CutMix_NewAnalyzer_500k/models/net_g_500000.pth --tag v3new_a2_500k_realhaze
python scripts/evaluate_cdd11_full.py --mode full --backbone restormer --num_types 10 \
  --analysis_config options/sev10d/stage2_cdd_restormer_enctap.yml --generator $E/net_g_latest.pth --extractor $E/net_extractor_latest.pth $OUT \
  --ckpt $X/SevFull_PlanB_Restormer_S1_EncTapMap_C256B16_FFT05_500k/models/net_g_500000.pth --tag v2_c256b16_fft05_500k_realhaze
python scripts/paired_compare.py v3new_a2_500k_realhaze v2_c256b16_fft05_500k_realhaze
```

The JSON `per_setting` gives the all-images score per set. Papers that train on these sets test on 5 held-out
pairs (Dense-Haze / NH-HAZE 51-55, O-HAZE 41-45); score that split from `per_image`:

```bash
python - /scratch/p26cs0003/krish/sevdcpt/eval/v3new_a2_500k_realhaze.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); split = {"dense_haze": 51, "nh_haze": 51, "o_haze": 41}
for g, first in split.items():
    rows = [r for r in d["per_image"] if r["group"] == g]
    test = [r for r in rows if int(r["id"].split("_")[-1]) >= first]
    mean = lambda rs, k: sum(r[k] for r in rs) / len(rs)
    print(f"{g:11s} all {len(rows):2d}: {mean(rows,'psnr'):.2f} / {mean(rows,'ssim'):.3f}   test {len(test)}: {mean(test,'psnr'):.2f} / {mean(test,'ssim'):.3f}")
PY
```

### 3. Published numbers to compare with (PSNR / SSIM)

| Set | Trained on the set itself (50 or 40 pairs), 5-pair test | Trained on RESIDE OTS, tested without finetuning |
|---|---|---|
| Dense-Haze | ConvIR (TPAMI 2024) 17.45 / 0.648, Dehamer (CVPR 2022) 16.62 / 0.560 | none found |
| NH-HAZE | ConvIR 20.65 / 0.807, Dehamer 20.66 / 0.684, FFA-Net 19.87 / 0.692 | FFA-Net 14.8 / 0.638, MSBDN 14.1 / 0.602, GridDehazeNet 13.4 / 0.548, FGDNet 15.8 / 0.648 |
| O-HAZE | ConvIR 25.25 / 0.784 | FFA-Net 18.3 / 0.766, MSBDN 18.2 / 0.750, GridDehazeNet 17.2 / 0.712, FGDNet 19.1 / 0.786 |

Sources: ConvIR README (github.com/c-yn/ConvIR); Dehamer / FFA-Net rows as tabulated in HAA-Net (arXiv 2407.11505);
RESIDE-OTS rows from FGDNet (MDPI Algorithms 19(5):341, 2026; test images and resolution not stated). Only the
right-hand column is a like-for-like zero-shot comparison; the left-hand column trained on the same camera and haze.
