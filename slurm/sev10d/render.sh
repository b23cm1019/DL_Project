#!/bin/bash
# Sev10D phase 7 (CPU): render all shards in parallel, then finalize manifests.
# Pilot: sbatch --export=ALL,LIMIT=50 slurm/sev10d/render.sh   (renders 50 rows per shard, no finalize)
#SBATCH --job-name=s10_render
#SBATCH --partition=phd
#SBATCH --exclude=cn07,dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=/scratch/p26cs0003/krish/logs/s10_render_%j.out
#SBATCH --error=/scratch/p26cs0003/krish/logs/s10_render_%j.err
set -euo pipefail
cd /csehome/p26cs0003/krish/projects/DL_Project
source /etc/profile.d/modules.sh 2>/dev/null || source /etc/profile.d/lmod.sh
module purge 2>/dev/null || true
module load python/3.10.pytorch
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ROOT=/scratch/p26cs0003/krish/sev10d_v1
BINS=${BINS:-$ROOT/calibration/severity_bins_v1_calibrated.yml}
SHARDS=${SHARDS:-32}
pids=()
for s in $(seq 0 $((SHARDS - 1))); do
  python3 scripts/sev10d/render_plan.py --bins "$BINS" --shard-index "$s" --num-shards "$SHARDS" --limit "${LIMIT:-0}" &
  pids+=("$!")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
[[ $status == 0 ]] || exit $status
if [[ "${LIMIT:-0}" == 0 ]]; then
  python3 scripts/sev10d/finalize_render.py --workers 32
fi
