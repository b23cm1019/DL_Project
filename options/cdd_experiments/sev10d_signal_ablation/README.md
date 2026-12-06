# Signal ablation S0 / S1 / P1 / P2 on the new server

The previous Plan B Restormer pipeline is kept fixed (Stage 3 recipe of D0:
`sev10d_data_ablation/restormer_planb_sev10d_data_500k.yml`). Only the severity signal changes:

| Arm | Condition | Init | Compared with |
|---|---|---|---|
| D0 (runs on the old cluster) | pooling-head vector [10,4] | Sev10D-data Stage 2 | old Plan B (data effect) |
| **S0** | EncTap head, image-level vector [10,4] | EncTap Stage 2 | D0 (head effect) |
| **S1** | S0 + EncTap map [10,4,H/8,W/8] used per pixel | EncTap Stage 2 | S0 (spatial-signal effect) |
| **P1** | S0 + output colour head (per-image RGB gain/offset from the condition + full-image colour statistics) | EncTap Stage 2 | S0 (colour-head effect) |
| **P2** | S0 with scale-matched FiLM: coarse sites see only low/haze, the finest skip/decoder only the local types | EncTap Stage 2 | S0 (placement effect) |

All three use the same 750k cosine, stopped at 500k (bf16, fused LayerNorm, compile, batch 32 x 1).
The **screen** is `net_g_100000` of each run on the full 2,200-image CDD-11 test set.

## 0. One-time setup (new server)

```bash
cd <repo on the new server>
git fetch origin && git checkout restormer-proposed-portable && git pull

# every shell that caches, trains or evaluates needs these two variables
export SEV10D_REMAP=/scratch/p26cs0003/krish=/ihub/homedirs/sc_hrrs/krish/dataset
export SEV10D_ENV=/path/to/activate_env.sh    # a script that activates the Python env (torch, cv2, yaml, ...)
source "$SEV10D_ENV"
```

Paths in configs, manifests and the commands below are the OLD cluster's paths (`/scratch/p26cs0003/krish/...`);
`SEV10D_REMAP` maps them to `/ihub/homedirs/sc_hrrs/krish/dataset/...` when files are read or written.
Inputs used here (all transferred in G1/G2): `datasets/CDD11`, `stage0_official_r4_improved/manifests`,
`experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models/net_{g,extractor}_latest.pth`.

## 1. Cache the EncTap logits (once, shared by S0, S1, P1 and P2)

```bash
python scripts/sev10d/cache_logits.py --limit 2            # 1-minute check, writes <cache>/debug
python scripts/sev10d/cache_logits.py                      # full: 15,213 images, ~11 GB, ~30-60 min on one GPU
cat /ihub/homedirs/sc_hrrs/krish/dataset/sev10d_v1/stage3_cdd11_restormer_enctap_logits/condition_report.json
```

Expect `train_rows 13013`, `monitor_rows 220`, `test_rows 2200`. The cache refuses to overwrite itself.

## 2. Train (one GPU per run; S0 and S1 can run at the same time on two GPUs)

```bash
D=options/cdd_experiments/sev10d_signal_ablation
# optional GPU smoke test first (200 updates, separate *_smoke experiment dir)
CUDA_VISIBLE_DEVICES=0 SMOKE_ITERS=200 CONFIG=$D/restormer_s1_enctap_map_500k.yml bash slurm/sev10d/train.sh

mkdir -p logs
CUDA_VISIBLE_DEVICES=0 SEV10D_PORT=29671 CONFIG=$D/restormer_s0_enctap_vector_500k.yml \
  nohup bash slurm/sev10d/train.sh > logs/s0.out 2>&1 &
CUDA_VISIBLE_DEVICES=1 SEV10D_PORT=29672 CONFIG=$D/restormer_s1_enctap_map_500k.yml \
  nohup bash slurm/sev10d/train.sh > logs/s1.out 2>&1 &

# arm P (same cache, same init as S0; no new caching step)
CUDA_VISIBLE_DEVICES=2 SEV10D_PORT=29673 CONFIG=$D/restormer_p1_colour_head_500k.yml \
  nohup bash slurm/sev10d/train.sh > logs/p1.out 2>&1 &
CUDA_VISIBLE_DEVICES=3 SEV10D_PORT=29674 CONFIG=$D/restormer_p2_scale_matched_500k.yml \
  nohup bash slurm/sev10d/train.sh > logs/p2.out 2>&1 &
```

- With Slurm on that server, use `sbatch --partition=<p> --output=logs/%x_%j.out --error=logs/%x_%j.err
  --export=ALL,CONFIG=... slurm/sev10d/train.sh` (the `#SBATCH` lines in the script name the old cluster).
- Resume after a crash or stop: the same command with `AUTO_RESUME=1`.
- Out of memory: in the config set `batch_size_per_gpu: 16` and `accumulation_steps: 2` (effective batch stays 32).
- If `torch.compile` fails on that GPU or PyTorch build: `compile: false` (same math, slower).
- Progress: `grep "iter:" <exp>/train_*.log | tail -2`; checkpoints every 25k in `<exp>/models/net_g_<iter>.pth`;
  `<exp>` = `/ihub/homedirs/sc_hrrs/krish/dataset/sevdcpt/experiments/SevFull_PlanB_Restormer_{S0_EncTapVector,S1_EncTapMap,P1_ColourHead,P2_ScaleMatched}_500k`.
- Time: ~0.36 s/update on a 96 GB Blackwell (as Plan B) -> 100k ~10 h, 500k ~50 h; slower GPUs proportionally.
- Disk: ~10 GB per run (checkpoints + training states every 25k).

## 3. Evaluate a checkpoint (full CDD-11 test, per-image results for paired comparison)

```bash
E=/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models
X=/scratch/p26cs0003/krish/sevdcpt/experiments
COMMON="--mode full --backbone restormer --num_types 10 --analysis_config options/sev10d/stage2_cdd_restormer_enctap.yml \
  --generator $E/net_g_latest.pth --extractor $E/net_extractor_latest.pth --out_dir /scratch/p26cs0003/krish/sevdcpt/eval"

python scripts/evaluate_cdd11_full.py $COMMON \
  --ckpt $X/SevFull_PlanB_Restormer_S0_EncTapVector_500k/models/net_g_100000.pth --tag s0_enctap_vector_100k
python scripts/evaluate_cdd11_full.py $COMMON --map \
  --ckpt $X/SevFull_PlanB_Restormer_S1_EncTapMap_500k/models/net_g_100000.pth --tag s1_enctap_map_100k
python scripts/evaluate_cdd11_full.py $COMMON --colour_head \
  --ckpt $X/SevFull_PlanB_Restormer_P1_ColourHead_500k/models/net_g_100000.pth --tag p1_colour_head_100k
python scripts/evaluate_cdd11_full.py $COMMON --scale_matched \
  --ckpt $X/SevFull_PlanB_Restormer_P2_ScaleMatched_500k/models/net_g_100000.pth --tag p2_scale_matched_100k
```

`--map` only for S1; `--colour_head` only for P1; `--scale_matched` only for P2. The evaluator refuses a P
checkpoint whose weights do not match the flag. Results: `/ihub/homedirs/sc_hrrs/krish/dataset/sevdcpt/eval/<tag>.json` (+ `.csv`), about
1-1.5 h per checkpoint (Plan B's evaluation took ~2.1 s/image, mostly full-resolution inference + SSIM on CPU). Copy the JSONs back to the old cluster (`/scratch/p26cs0003/krish/sevdcpt/eval/`) for the
paired comparison with D0 (`/scratch/p26cs0003/krish/analysis/paired.py`).
