#!/bin/bash
# Sev10D phase 2.5-3 + 6 (1 GPU): CLIP routing -> freeze sources -> render plan -> assets (clean 720, light, DPT_Large depth, snow masks).
# cu118 wheels: exclude the Blackwell node (cn07).
#SBATCH --job-name=s10_assets
#SBATCH --partition=phd
#SBATCH --exclude=cn07
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=0-12:00:00
#SBATCH --output=/scratch/p26cs0003/krish/logs/s10_assets_%j.out
#SBATCH --error=/scratch/p26cs0003/krish/logs/s10_assets_%j.err
set -euo pipefail
cd /csehome/p26cs0003/krish/projects/DL_Project
source /etc/profile.d/modules.sh 2>/dev/null || source /etc/profile.d/lmod.sh
module purge 2>/dev/null || true
module load python/3.10.pytorch
export PYTHONNOUSERSITE=1 HF_HOME=/scratch/p26cs0003/krish/hf_home XDG_CACHE_HOME=/scratch/p26cs0003/krish/clip_cache
ROOT=/scratch/p26cs0003/krish/sev10d_v1
if [[ ! -s $ROOT/sources/pool_routed.jsonl ]]; then
  /scratch/p26cs0003/krish/envs/lsdir_clip_routing_py310/bin/python scripts/sev10d/route_sources.py --workers 12
fi
if [[ ! -s $ROOT/sources/sources_v1.jsonl ]]; then
  python3 scripts/sev10d/freeze_sources.py
fi
# Plan depends only on sources (bins apply at render time): build it now so an infeasible pool fails fast.
if [[ ! -s $ROOT/plans/summary.json ]]; then
  python3 scripts/sev10d/build_plan.py
fi
export TORCH_HOME=$ROOT/torch_cache
/scratch/p26cs0003/krish/envs/lsdir_midas_assets_py310/bin/python scripts/sev10d/prepare_assets.py --workers 16
