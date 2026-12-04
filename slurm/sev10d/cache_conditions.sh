#!/bin/bash
# Sev10D Stage 3 conditions (GPU, after Stage 2): frozen analysis copy on every full CDD-11 image.
#   sbatch slurm/sev10d/cache_conditions.sh
#SBATCH --job-name=s10_cache
#SBATCH --partition=phd
#SBATCH --nodelist=cn07
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0-06:00:00
#SBATCH --output=/scratch/p26cs0003/krish/logs/s10_cache_%j.out
#SBATCH --error=/scratch/p26cs0003/krish/logs/s10_cache_%j.err
set -euo pipefail
cd /csehome/p26cs0003/krish/projects/DL_Project
source slurm/_cluster_env.sh
python scripts/sev10d/cache_conditions.py "$@"
