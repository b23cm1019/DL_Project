#!/bin/bash
# Sev10D raw-source download (CPU only). Usage:
#   sbatch --export=ALL,GROUP=A slurm/sev10d/fetch.sh     # HF mirrors (DFWB, Rain, GoPro, DPDD, OTS)
#   sbatch --export=ALL,GROUP=B slurm/sev10d/fetch.sh     # Snow100K (Drive), LOLv1, SOTS, CSD
# Resumable: resubmitting skips files that are already complete.
#SBATCH --job-name=s10_fetch
#SBATCH --partition=phd
#SBATCH --exclude=cn07,dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=/scratch/p26cs0003/krish/logs/s10_fetch_%x_%j.out
#SBATCH --error=/scratch/p26cs0003/krish/logs/s10_fetch_%x_%j.err
set -euo pipefail
: "${GROUP:?set GROUP=A or GROUP=B}"
cd /csehome/p26cs0003/krish/projects/DL_Project
source /etc/profile.d/modules.sh 2>/dev/null || source /etc/profile.d/lmod.sh
module purge 2>/dev/null || true
module load python/3.10.pytorch
export PYTHONNOUSERSITE=1 HF_HOME=/scratch/p26cs0003/krish/hf_home HF_HUB_ENABLE_HF_TRANSFER=0
python3 scripts/sev10d/fetch_sources.py --group "$GROUP" --workers "${WORKERS:-6}"
