#!/bin/bash
# Sev10D phase 2.1-2.3 (CPU): inventory + decode audit, GoPro subsampling, de-dup, test/CDD-11 leakage screen.
#SBATCH --job-name=s10_sources
#SBATCH --partition=phd
#SBATCH --exclude=cn07,dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=0-08:00:00
#SBATCH --output=/scratch/p26cs0003/krish/logs/s10_sources_%j.out
#SBATCH --error=/scratch/p26cs0003/krish/logs/s10_sources_%j.err
set -euo pipefail
cd /csehome/p26cs0003/krish/projects/DL_Project
source /etc/profile.d/modules.sh 2>/dev/null || source /etc/profile.d/lmod.sh
module purge 2>/dev/null || true
module load python/3.10.pytorch
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=24
python3 scripts/sev10d/build_inventory.py --workers 24
python3 scripts/sev10d/screen_sources.py
