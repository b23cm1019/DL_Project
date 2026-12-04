#!/bin/bash
# Sev10D dense supervision (CPU): re-render every Stream B record with maps (pixel-identity checked),
# store per-cell strength maps, then merge + local-bin edges (data/maps/{train,val}.jsonl, map_edges.json).
#SBATCH --job-name=s10_maps
#SBATCH --partition=phd
#SBATCH --exclude=cn07,dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=0-08:00:00
#SBATCH --output=/scratch/p26cs0003/krish/logs/s10_maps_%j.out
#SBATCH --error=/scratch/p26cs0003/krish/logs/s10_maps_%j.err
set -euo pipefail
cd /csehome/p26cs0003/krish/projects/DL_Project
source /etc/profile.d/modules.sh 2>/dev/null || source /etc/profile.d/lmod.sh
module purge 2>/dev/null || true
module load python/3.10.pytorch
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SHARDS=${SHARDS:-32}
pids=()
for s in $(seq 0 $((SHARDS - 1))); do
  python3 scripts/sev10d/render_maps.py --shard-index "$s" --num-shards "$SHARDS" &
  pids+=("$!")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
[[ $status == 0 ]] || exit $status
python3 scripts/sev10d/render_maps.py --finalize
