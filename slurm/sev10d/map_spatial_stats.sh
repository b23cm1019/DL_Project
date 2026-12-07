#!/bin/bash
#SBATCH --job-name=s10_mapstat
#SBATCH --partition=phd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0-03:00:00
#SBATCH --output=/scratch/p26cs0003/krish/logs/s10_mapstat_%j.out
#SBATCH --error=/scratch/p26cs0003/krish/logs/s10_mapstat_%j.err
# Spatial content of the EncTap Stage 2 severity maps on all 2,200 CDD-11 test images
# (scripts/sev10d/map_spatial_stats.py). Analysis copy only, no restorer: any 24 GB GPU is enough.
set -euo pipefail
cd /csehome/p26cs0003/krish/projects/DL_Project
source slurm/_cluster_env.sh
python scripts/sev10d/map_spatial_stats.py "$@"
