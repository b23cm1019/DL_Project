#!/bin/bash
# Sev10D phase 5-6 + 8 (CPU): calibration gate -> render plan -> Stream A manifests.
#SBATCH --job-name=s10_calplan
#SBATCH --partition=phd
#SBATCH --exclude=cn07,dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=0-06:00:00
#SBATCH --output=/scratch/p26cs0003/krish/logs/s10_calplan_%j.out
#SBATCH --error=/scratch/p26cs0003/krish/logs/s10_calplan_%j.err
set -euo pipefail
cd /csehome/p26cs0003/krish/projects/DL_Project
source /etc/profile.d/modules.sh 2>/dev/null || source /etc/profile.d/lmod.sh
module purge 2>/dev/null || true
module load python/3.10.pytorch
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ROOT=/scratch/p26cs0003/krish/sev10d_v1
python3 scripts/sev10d/calibrate_bins.py --workers "${WORKERS:-32}"
python3 - <<'PY'
import json; r=json.load(open("/scratch/p26cs0003/krish/sev10d_v1/calibration/calibration_report.json"))
assert r["gate_pass"], "calibration gate failed: a type is not monotonic in its bins"
PY
[[ -s $ROOT/plans/summary.json ]] || python3 scripts/sev10d/build_plan.py
python3 scripts/sev10d/build_real_manifests.py
