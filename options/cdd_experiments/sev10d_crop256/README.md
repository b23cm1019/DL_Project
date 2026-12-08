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

- Out of memory at batch 16: set `batch_size_per_gpu: 8` and `accumulation_steps: 2` in BOTH configs (effective batch stays 16).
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
