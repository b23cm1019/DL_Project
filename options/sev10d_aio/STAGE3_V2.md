# Rebuild v2: Stage 1 cosine tail, Stage 3 with residual rescaling, and the hybrid Stream B test (new server)

Checkout: `DL_Project_aio_s3` (branch `sev10d-aio-stage3`) = the `DL_Project_aio` tree the new server's Stage 1 runs
from, plus the files listed in §0. **Unpack it into its own folder.** Never overwrite the checkout the running Stage 1
imports from. Everything else (remap rule, env wrapper, `check_inputs`) is as in `NEW_SERVER.md` §2–3.

Two independent pieces:
- **Part 1 (main result):** per-benchmark Stage 1 v2 → cosine tail → Stage 3 (pilot recipe at the first run's length,
  with and without residual rescaling) → full test.
- **Part 2 (ablation):** hybrid Stream B (rebuild plan + Sev10D v2 physical haze / rain / noise, p = 0.5) → Stage 1 →
  the same tail → analyzer comparison on identical validation sets → optional Stage 3.

No Stage 2 in either part: the rebuild's Stage 1 Stream A already holds the benchmark's own real pairs (held-out
images removed); the cosine tail supplies the learning-rate annealing Stage 2 used to give.

## 0. What changed against `DL_Project_aio`

| File | Change |
|---|---|
| `basicsr/all_in_one_train.py` | `val.val_at_start: true` (opt-in): validate the initial weights before the loop (needed by the eval-only configs, `total_iter: 0`) |
| `basicsr/models/sev10d_model.py` | analyzer validation: cuDNN autotune off (images of many sizes), log line names the val set |
| `scripts/sev10d/build_aio_manifests.py` | `--rescale OUT_DIR`, `--heldout_eval_rows --bench`, `--split_cache` also writes `train_dev_orig.jsonl` |
| `scripts/sev10d/cache_logits.py` | keeps the `aug` tag of rescaled rows |
| `sev10d/phys.py` (new), `sev10d/ops.py`, `scripts/sev10d/render_plan.py`, `render_maps.py` | hybrid formation (only with a `phys` block in the bins; otherwise pixel-identical to v2, checked on 40 renders) |
| `options/sev10d_aio/severity_bins_v3_hybrid.yml` (new) | v2-aio bins + `phys` block |
| `options/sev10d_aio/stage1_*_{v2,v3hyb}_{cos,eval100k,xeval}.yml`, `stage1_*_v3hyb.yml`, `stage3_*_{v2,v3hyb}_*k_{rs,orig}.yml` (new) | configs below |

## 1. Extra data on the new server

Same root `$K` and layout as `NEW_SERVER.md` §1. Stage 3 training reads the same training images as Stage 1
(already there). Add:

| Path (old cluster) | Size | For |
|---|---|---|
| `/scratch/p26cs0003/krish/datasets/standard/test/{SOTS_outdoor,rain/Rain100L,denoise/CBSD68,GoPro}` | 2.6 GB | final test (3D / 5D) |
| `/scratch/p26cs0003/krish/datasets/standard/LOLv1/eval15` | 11 MB | final test (5D) |
| `/scratch/p26cs0003/krish/sev10d_v1/aio/test_{3d,5d}.jsonl` | <1 MB | final test manifests |
| `/scratch/p26cs0003/hrusikesh/sev10d_v2/assets/depth_index.jsonl` + `depthpro_extra_*.pack` | 2.1 GB | Part 2 only (Depth Pro metric depth) |
| `/scratch/p26cs0003/hrusikesh/sev10d_v2/assets/rain_streak_db/databases.zip` | 53 MB | Part 2 only (Garg–Nayar streaks) |

Put Hrusikesh's assets under `$K/hrusikesh_sev10d_v2/assets/` and extend the remap rule (the depth index stores
old-cluster pack paths):
```bash
export SEV10D_REMAP="$SEV10D_REMAP;/scratch/p26cs0003/hrusikesh/sev10d_v2=$K/hrusikesh_sev10d_v2"
```
Canonical paths used below (all remapped by the existing rule): rescaled copies
`/scratch/p24cs0203/sev10d_aio_v2/rescale`, Stage 3 caches `/scratch/p24cs0203/sev10d_aio_v2/stage3_aio${B}_{v2,v3hyb}_logits`,
hybrid corpora `/scratch/p24cs0203/sev10d_aio_v2/aio${B}_hybrid`. In shell commands use the remapped `$K/...` form.

## Part 1

Set `B=3d` or `B=5d`; `E=$K/experiments`; `S1=Sev10D_Stage1_Restormer_EncTap_AIO${B^^}v2`.

### 1a. Held-out real pairs for analyzer validation (CPU, seconds; once per benchmark)
```bash
python scripts/sev10d/build_aio_manifests.py --root $K/sev10d_v1 --heldout_eval_rows --bench $B
```
Writes `aio/heldout_eval_${B}.jsonl`: 5D 315 rows (haze 200, rain 20, noise25 50, motion 20, low 25), 3D 370 rows
(haze 200, rain 20, noise15/25/50 × 50). These images are in no training stage.

### 1b. Cosine tail (GPU, ~6 h) — can start as soon as `$E/$S1/models/net_g_80000.pth` exists
```bash
C=options/sev10d_aio/stage1_restormer_enctap_aio${B}_v2_cos.yml; P=$([ $B = 3d ] && echo 29791 || echo 29792)
check_inputs $C
CONFIG=$C SEV10D_PORT=$P SMOKE_ITERS=50 bash slurm/sev10d/train.sh        # then delete the *_smoke folder
CONFIG=$C SEV10D_PORT=$P AUTO_RESUME=1 nohup bash slurm/sev10d/train.sh > $K/sev10d_aio_v2/stage1_${B}_cos.log 2>&1 &
```
Init = the constant run's 80k weights (weights only; its `ConstantLR` state has no scheduler to resume), 20k updates,
`CosineAnnealingRestartLR` g 3e-4 → 1e-6, extractor 1e-4 → 1e-6, 500-step warmup for the fresh AdamW moments,
everything trainable, same data and losses. It validates at iter 0 (= the 80k weights), 10k and 20k.

### 1c. Score the constant 100k weights on the same sets (GPU, ~15 min, after the constant run ends)
```bash
C=options/sev10d_aio/stage1_restormer_enctap_aio${B}_v2_eval100k.yml; P=$([ $B = 3d ] && echo 29793 || echo 29794)
CONFIG=$C SEV10D_PORT=$P bash slurm/sev10d/train.sh > $K/sev10d_aio_v2/stage1_${B}_eval100k.log 2>&1
```
`total_iter: 0`: no update, one validation pass (`val_at_start`).

### 1d. Choose the analyzer (rule fixed 2027-01-02, before any number)
From the two logs, read the lines `Sev10D validation [aio_${B}_heldout_real] ...` and `[sev10d_streamB_val_v2] ...`:
```bash
grep -h "Sev10D validation" $E/${S1}_cos80k/train_*.log $E/${S1}_eval100k/train_*.log
```
Score = mean of `type_exact_match` on `heldout_real` and `severity_accuracy` on `streamB_val_v2`.
**Use the cosine tail (20k) unless its score is lower than the constant 100k's by more than 0.005.** Then copy it
to the fixed name every later config reads:
```bash
mkdir -p $E/${S1}_final/models
cp $E/${S1}_cos80k/models/net_g_latest.pth $E/${S1}_final/models/net_g_latest.pth
cp $E/${S1}_cos80k/models/net_extractor_latest.pth $E/${S1}_final/models/net_extractor_latest.pth
echo "cos80k (score ... vs constant ...)" > $E/${S1}_final/CHOSEN.txt
```
(For the constant one, copy `net_g_100000.pth` / `net_extractor_100000.pth` to the same two `_latest` names.)

### 1e. Residual-rescaled copies (CPU, ~10 min; once, shared by 3D and 5D)
```bash
python scripts/sev10d/build_aio_manifests.py --root $K/sev10d_v1 --rescale /scratch/p24cs0203/sev10d_aio_v2/rescale --workers 24
```
Expected `summary.json`: rain 720 copies (180 images × 4), haze 7,056 (1,764 scenes × 4: the 97 OTS scenes that are
near-duplicates of SOTS test images and the held-out scenes get no copies); `train_3d_rescale` 95,543 rows,
`train_5d_rescale` 98,131 rows. About 4 GB of PNGs. Rule (fixed before results): I_α = J + α(I − J), α ~ U[0.6, 1.2],
K = 4, only rain (O = B + S) and haze (1 − t′ = α(1 − t), capped at the airlight); motion, low light and noise unchanged.

### 1f. Stage 3 conditions (GPU, ~1–2 h per benchmark)
```bash
CA=$K/sev10d_aio_v2/stage3_aio${B}_v2_logits
python scripts/sev10d/cache_logits.py --config options/sev10d_aio/stage1_restormer_enctap_aio${B}_v2_cos.yml \
  --generator $E/${S1}_final/models/net_g_latest.pth --extractor $E/${S1}_final/models/net_extractor_latest.pth \
  --train_manifest $K/sev10d_aio_v2/rescale/train_${B}_rescale.jsonl --out $CA
python scripts/sev10d/build_aio_manifests.py --root $K/sev10d_v1 --split_cache $CA --bench $B
```
`--config` only supplies the network definition. The split prints: 5D `train_dev` 90,736 / `train_dev_orig` 82,960 /
`heldout` 315; 3D `train_dev` 88,373 / `train_dev_orig` 80,597 / `heldout` 370. One cache serves both Stage 3 variants.

### 1g. Stage 3 (GPU, 5D ~3.6 days, 3D ~3.1 days on a 96 GB card)
| Config | Train rows | Port |
|---|---|---|
| `stage3_5d_restormer_f_v2_381k_rs.yml` | `train_dev` (with rescaled copies) | 29822 |
| `stage3_3d_restormer_f_v2_334k_rs.yml` | same | 29821 |
| `stage3_5d_restormer_f_v2_381k_orig.yml` | `train_dev_orig` (control, no copies) | 29824 |
| `stage3_3d_restormer_f_v2_334k_orig.yml` | same | 29823 |

Recipe (all four): Arm F network / losses, crop 256 × batch 16, EMA 0.999, bf16, init = the chosen Stage 1 net_g;
task counts per batch 5D haze 7 / noise 3 / rain 2 / motion 3 / low 1, 3D haze 7 / noise 7 / rain 2; 381k / 334k
updates (as the first run); WSD: 2k warmup, 3e-4 constant to 80 % (305k / 267k), cosine to 1e-6; held-out validation
every 10k (per-image dump in `<experiments_root>/heldout/`), checkpoints every 10k.
```bash
C3=options/sev10d_aio/stage3_${B}_restormer_f_v2_$([ $B = 3d ] && echo 334k || echo 381k)_rs.yml   # or _orig
check_inputs $C3
CONFIG=$C3 SEV10D_PORT=<port> SMOKE_ITERS=200 bash slurm/sev10d/train.sh     # then delete the *_smoke folder
CONFIG=$C3 SEV10D_PORT=<port> AUTO_RESUME=1 nohup bash slurm/sev10d/train.sh > $K/sev10d_aio_v2/$(basename $C3 .yml).log 2>&1 &
```
Needs a 96 GB card (16 crops of 256² in one micro-batch, as the pilot). On an 80 GB card use the `_80g.yml` twin of
the same config (`C3=${C3%.yml}_80g.yml`): 2 micro-batches of 8 with gradient accumulation, `task_per_batch` alternating
between two dicts so every update holds exactly the same task counts (3D 4/3/1 + 3/4/1 = 7/7/2; 5D 4/2/1/1/0 +
3/1/1/2/1 = 7/3/2/3/1). Same name / experiments_root / port as the 96 GB config, so 1h is unchanged; run only ONE of
the two per arm, and smoke it (200 its) on the 80 GB card first.
GPU priority if fewer than four are free: 5D `_rs` → 3D `_rs` → 5D `_orig` → 3D `_orig`.

### 1h. Test (the FINAL checkpoint only, full test sets)
```bash
N=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['name'])" $C3)   # e.g. SevAIO5Dv2_Restormer_F_381k_rs
python scripts/evaluate_cdd11_full.py --mode full --backbone restormer --num_types 10 --map \
  --analysis_config options/sev10d_aio/stage1_restormer_enctap_aio${B}_v2_cos.yml \
  --generator $E/${S1}_final/models/net_g_latest.pth --extractor $E/${S1}_final/models/net_extractor_latest.pth \
  --ckpt $K/sevdcpt/experiments/$N/models/net_g_latest.pth \
  --manifest $K/sev10d_v1/aio/test_${B}.jsonl --protocol aio --tag $N --out_dir $K/sevdcpt/eval
```
Copy `$K/sevdcpt/eval/$N.json` back to the old cluster. The paper reports `_orig` as the number comparable to
published methods and `_rs` marked "† residual rescaling, same data and budget", plus the per-task difference.

## Part 2: hybrid Stream B (5D first; 3D only if a GPU is spare)

### 2a. Render the hybrid corpus (CPU, ~1 h on 24 cores)
Same plan as `aio${B}` (checked by hash), so records, scenes, bins and every parameter draw are identical; only the
formation of haze / rain / noise is mixed (p = 0.5 each, seeded by the render seed). Low light and motion unchanged.
```bash
V1=$K/sev10d_v1; R=$K/sev10d_aio_v2/aio${B}_hybrid; HV=$K/hrusikesh_sev10d_v2/assets; NS=60; N=24
mkdir -p $R/calibration $R/logs && cp -r $K/sev10d_aio_v2/aio${B}/plans $R/
cp options/sev10d_aio/severity_bins_v3_hybrid.yml $R/calibration/
sha256sum $R/plans/train.jsonl $R/plans/val.jsonl        # must equal the aio${B} hashes in NEW_SERVER.md
A="--root $R --assets $V1/assets --bins $R/calibration/severity_bins_v3_hybrid.yml --depth-index $HV/depth_index.jsonl --streaks $HV/rain_streak_db/databases.zip"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 0 $((NS-1)) | xargs -P $N -I{} sh -c "python scripts/sev10d/render_plan.py $A --shard-index {} --num-shards $NS > $R/logs/render_{}.log 2>&1"
grep -l Traceback $R/logs/render_*.log                    # must print nothing
python scripts/sev10d/finalize_render.py --root $R --workers $N --card "Sev10D hybrid Stream B (aio$B, v3-hybrid); see STAGE3_V2.md" > $R/logs/finalize.log 2>&1
seq 0 $((NS-1)) | xargs -P $N -I{} sh -c "python scripts/sev10d/render_maps.py $A --shard-index {} --num-shards $NS > $R/logs/maps_{}.log 2>&1"
grep -l -E "Traceback|AssertionError" $R/logs/maps_*.log  # must print nothing (re-render is pixel-checked)
python scripts/sev10d/render_maps.py $A --finalize > $R/logs/maps_finalize.log 2>&1
python - $R <<'PY'
import json, sys, collections
c = collections.Counter(f"{t}:{f}" for l in open(sys.argv[1] + "/data/manifests/train.jsonl")
                        for t, f in json.loads(l).get("formation", {}).items())
print(dict(sorted(c.items())))           # expect roughly half phys for each of haze, rain, noise
PY
```
Look at a few renders with the preview snippet of `NEW_SERVER.md` B1 (point it at `$R`).

### 2b. Stage 1 hybrid (~30 h), tail, scoring
```bash
C1=options/sev10d_aio/stage1_restormer_enctap_aio${B}_v3hyb.yml; P1=$([ $B = 3d ] && echo 29801 || echo 29802)
check_inputs $C1; CONFIG=$C1 SEV10D_PORT=$P1 SMOKE_ITERS=200 bash slurm/sev10d/train.sh
CONFIG=$C1 SEV10D_PORT=$P1 AUTO_RESUME=1 nohup bash slurm/sev10d/train.sh > $K/sev10d_aio_v2/stage1_${B}_v3hyb.log 2>&1 &
```
Then 1b–1d with `_v3hyb_cos.yml` (ports 29811/29812) and `_v3hyb_eval100k.yml` (29813/29814), the same rule,
copying to `Sev10D_Stage1_Restormer_EncTap_AIO${B^^}v3hyb_final`. Both hybrid configs validate on held-out real pairs
and on BOTH Stream B val sets. Finally score the chosen v2 analyzer on the hybrid val set too:
```bash
CONFIG=options/sev10d_aio/stage1_restormer_enctap_aio${B}_v2_xeval.yml SEV10D_PORT=$([ $B = 3d ] && echo 29795 || echo 29796) bash slurm/sev10d/train.sh
```
Comparison table (v2 final vs hybrid final, identical images): held-out real `type_exact_match` / `type_micro_f1`
(the real-image robustness the hybrid is meant to improve), Stream B v2 val and hybrid val `severity_accuracy`,
`map_presence_f1`, `map_local_bin_accuracy`.

### 2c. Optional Stage 3 with the hybrid analyzer
Cache as 1f with `..._v3hyb_cos.yml`, the `..._v3hyb_final` weights and `CA=$K/sev10d_aio_v2/stage3_aio${B}_v3hyb_logits`,
then `stage3_${B}_restormer_f_v3hyb_*k_rs.yml` (same recipe and rescaled rows as the v2 `_rs` run: a one-factor
comparison of the analyzer's Stream B). Test as 1h with the hybrid analyzer paths.

## Rules
- No edits in this checkout while any job runs from it (workers re-import code).
- `heldout_v2.json`, the plans and the bins are fixed; the rescale rule and the analyzer-choice rule above were fixed
  before any result.
- Report final checkpoints on the full test sets only.
