#!/bin/bash
# Sev10D GPU smoke of a whole variant in ONE job, through the real launcher path (torch.distributed, DDP):
#   Stage 1 (S1_ITERS updates) -> Stage 2 (S2_ITERS, from the smoke Stage 1) -> condition cache (48 images)
#   -> Stage 3 E5 and E2 (S3_ITERS each, from the smoke Stage 2, with validation at the end).
# Reports s/iter (from the training logs) and peak GPU memory per stage. Nothing here is a real result.
#   sbatch --export=ALL,VARIANT=enctap slurm/sev10d/smoke_chain.sh        (or VARIANT=dectap)
#SBATCH --job-name=s10_smoke
#SBATCH --partition=phd
#SBATCH --nodelist=cn07
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=0-04:00:00
#SBATCH --output=/scratch/p26cs0003/krish/logs/s10_smoke_%j.out
#SBATCH --error=/scratch/p26cs0003/krish/logs/s10_smoke_%j.err
set -euo pipefail
: "${VARIANT:?set VARIANT=enctap or VARIANT=dectap}"
cd "${SEV10D_REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}}"
source "${SEV10D_ENV:-slurm/_cluster_env.sh}"
SLURM_JOB_ID="${SLURM_JOB_ID:-$$}"
S1_ITERS=${S1_ITERS:-200}; S2_ITERS=${S2_ITERS:-100}; S3_ITERS=${S3_ITERS:-100}
SM="$(python -c "import sys; sys.path.insert(0, '.'); from sev10d.pack import remap; print(remap('/scratch/p26cs0003/krish/experiments/_smoke'))")/${VARIANT}_${SLURM_JOB_ID}"
mkdir -p "$SM"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MEMLOG="$SM/gpu_mem.log"
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$MEMLOG"; sleep 3; done ) &
MEMPID=$!
trap 'kill $MEMPID 2>/dev/null || true' EXIT

make_cfg() {   # make_cfg <src> <dst> <iters> <stage-tag> [stage3]
  python - "$@" "$SM" <<'PY'
import sys, yaml
sys.path.insert(0, ".")
from sev10d.pack import remap_text
src, dst, iters, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
stage3 = len(sys.argv) > 6 and sys.argv[5] == "stage3"
sm = sys.argv[-1]
opt = yaml.safe_load(remap_text(open(src).read()))
opt["name"] += "_smoke"
opt["path"]["experiments_root"] = f"{sm}/{tag}"
opt["train"]["total_iter"] = iters
opt["logger"].update(print_freq=max(1, iters // 10), save_checkpoint_freq=iters)
opt["val"]["val_freq"] = iters if stage3 else 10 ** 9
if tag == "s2":
    opt["path"]["pretrain_network_g"] = f"{sm}/s1/models/net_g_latest.pth"
    opt["path"]["pretrain_network_extractor"] = f"{sm}/s1/models/net_extractor_latest.pth"
    opt["cache_out"] = f"{sm}/cache"
if stage3:
    man = f"{sm}/cache/debug/manifests"
    opt["datasets"]["train"]["manifest"] = f"{man}/train_full.jsonl"
    opt["datasets"]["val"]["manifest"] = f"{man}/test_full.jsonl"     # smoke only: exercises full-image validation
    opt["path"]["pretrain_network_g"] = f"{sm}/s2/models/net_g_latest.pth"
yaml.safe_dump(opt, open(dst, "w"), sort_keys=False)
PY
}

run_stage() {  # run_stage <tag> <config>
  local tag=$1 cfg=$2 start mark
  mark=$(wc -l < "$MEMLOG" 2>/dev/null || echo 0)
  start=$(date +%s)
  python -m torch.distributed.run --nproc_per_node=1 --master-port $((20000 + (SLURM_JOB_ID % 40000))) \
    basicsr/severity_train.py -opt "$cfg" --launcher pytorch
  local peak
  peak=$(tail -n +"$((mark + 1))" "$MEMLOG" | sort -n | tail -1)
  echo "[SMOKE] $tag finished in $(( $(date +%s) - start )) s, peak GPU memory ${peak:-?} MiB"
  grep -h "time (data)" "$SM/$tag"/train_*.log 2>/dev/null | tail -2 | sed "s/^/[SMOKE] $tag /" || true
}

make_cfg "options/sev10d/stage1_restormer_${VARIANT}.yml" "$SM/s1.yml" "$S1_ITERS" s1
run_stage s1 "$SM/s1.yml"
make_cfg "options/sev10d/stage2_cdd_restormer_${VARIANT}.yml" "$SM/s2.yml" "$S2_ITERS" s2
run_stage s2 "$SM/s2.yml"
python scripts/sev10d/cache_conditions.py --config "$SM/s2.yml" --out "$SM/cache" --limit 48 \
  --generator "$SM/s2/models/net_g_latest.pth" --extractor "$SM/s2/models/net_extractor_latest.pth" | tail -3
for screen in e5_spatial_moe e2_global; do
  make_cfg "options/sev10d/stage3_${screen}_restormer_${VARIANT}.yml" "$SM/${screen}.yml" "$S3_ITERS" "$screen" stage3
  run_stage "$screen" "$SM/${screen}.yml"
done
echo "[SMOKE] all stages passed for VARIANT=$VARIANT ($SM)"
