#!/bin/bash
# Sev10D training launcher (one GPU on cn07). Usage:
#   sbatch --export=ALL,CONFIG=options/sev10d/stage1_nafnet.yml                     slurm/sev10d/train.sh
#   sbatch --export=ALL,CONFIG=options/sev10d/stage2_cdd_nafnet.yml,POST_CACHE=1    slurm/sev10d/train.sh
#   sbatch --export=ALL,CONFIG=options/sev10d/stage3_e5_spatial_moe_nafnet.yml      slurm/sev10d/train.sh
#   Restormer arm: the same with *_restormer.yml configs
# Options (environment):
#   AUTO_RESUME=1   resume from the latest training state
#   SMOKE_ITERS=N   GPU smoke run: same config, N iterations, no validation, separate *_smoke experiment dir
#   POST_CACHE=1    after training, cache Stage 3 conditions with the final Stage 2 checkpoints (same GPU)
# Another server (with or without Slurm): run from the repo with plain bash, e.g.
#   SEV10D_ENV=/path/activate_env.sh SEV10D_REMAP="/scratch/p26cs0003/krish=/data/krish" \
#   CONFIG=options/sev10d/stage3_e3_spatial_restormer_enctap.yml bash slurm/sev10d/train.sh
#   SEV10D_ENV    script to source instead of slurm/_cluster_env.sh (activates the Python env)
#   SEV10D_REMAP  old=new path prefix(es) applied to the config and to every manifest/pack path read
#SBATCH --job-name=s10_train
#SBATCH --partition=phd
#SBATCH --nodelist=cn07
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4-00:00:00
#SBATCH --output=/scratch/p26cs0003/krish/logs/s10_train_%j.out
#SBATCH --error=/scratch/p26cs0003/krish/logs/s10_train_%j.err
set -euo pipefail
: "${CONFIG:?set CONFIG=options/sev10d/<config>.yml}"
cd "${SEV10D_REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}}"
source "${SEV10D_ENV:-slurm/_cluster_env.sh}"
JOB_ID="${SLURM_JOB_ID:-$$}"

# Another server: rewrite this cluster's absolute paths in a private copy of the config.
if [[ -n "${SEV10D_REMAP:-}" ]]; then
  REMAP_CONFIG="${TMPDIR:-/tmp}/$(basename "${CONFIG%.yml}")_remap_${JOB_ID}.yml"
  python - "$CONFIG" "$REMAP_CONFIG" <<'PY'
import sys
sys.path.insert(0, ".")
from sev10d.pack import remap_text
open(sys.argv[2], "w").write(remap_text(open(sys.argv[1]).read()))
PY
  CONFIG="$REMAP_CONFIG"
  echo "[INFO] paths remapped (${SEV10D_REMAP}): $CONFIG"
fi

# GPU guard: MIN_GPU_MEM_GB=90 makes the job exit at once (code 3, before any training) when Slurm hands
# it a smaller GPU (cn07's GPUs have no gres types, so a queued job takes whichever GPU frees first).
if [[ -n "${MIN_GPU_MEM_GB:-}" ]]; then
  GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  if (( GPU_MIB < MIN_GPU_MEM_GB * 1000 )); then
    echo "[GUARD] got a ${GPU_MIB} MiB GPU, need >= ${MIN_GPU_MEM_GB} GB: exiting before training"
    exit 3
  fi
  echo "[GUARD] GPU has ${GPU_MIB} MiB (>= ${MIN_GPU_MEM_GB} GB): ok"
fi

if [[ -n "${SMOKE_ITERS:-}" ]]; then
  SMOKE_DIR="$(python -c "import sys; sys.path.insert(0, '.'); from sev10d.pack import remap; print(remap('/scratch/p26cs0003/krish/experiments/_smoke'))")"
  mkdir -p "$SMOKE_DIR"
  SMOKE_CONFIG="$SMOKE_DIR/$(basename "${CONFIG%.yml}")_smoke_${JOB_ID}.yml"
  python - "$CONFIG" "$SMOKE_CONFIG" "$SMOKE_ITERS" <<'PY'
import sys, yaml
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
opt = yaml.safe_load(open(src))
opt["name"] += "_smoke"
opt["path"]["experiments_root"] = opt["path"]["experiments_root"].rstrip("/") + "_smoke"
opt["train"]["total_iter"] = n
opt["val"]["val_freq"] = 10 ** 9
opt["logger"].update(print_freq=max(1, n // 20), save_checkpoint_freq=n)
yaml.safe_dump(opt, open(dst, "w"), sort_keys=False)
PY
  CONFIG="$SMOKE_CONFIG"
  echo "[INFO] smoke run: $SMOKE_ITERS iterations, config $CONFIG"
fi

# Preflight: every manifest / map / edges / pretrained checkpoint the config names must exist now.
python - "$CONFIG" <<'PY'
import sys, yaml
from pathlib import Path
opt = yaml.safe_load(open(sys.argv[1]))
need = [v for d in opt.get("datasets", {}).values() for k, v in d.items()
        if k in ("manifest", "map_manifest", "map_edges") and v]
need += [v for k, v in opt.get("path", {}).items() if k.startswith("pretrain_network") and v]
missing = [p for p in need if not Path(p).is_file()]
if missing:
    sys.exit("Missing inputs for this config:\n  " + "\n  ".join(missing))
print(f"[INFO] preflight ok: {len(need)} input files present")
PY

RESUME=()
[[ "${AUTO_RESUME:-0}" == "1" ]] && RESUME=(--auto_resume)
# Job-specific rendezvous port. _cluster_env.sh exports MASTER_PORT=29500 for everyone, which made two of
# our jobs on the same node collide (49333: EADDRINUSE); only SEV10D_PORT may override.
PORT="${SEV10D_PORT:-$((20000 + (JOB_ID % 40000)))}"
export MASTER_PORT="$PORT"
python -m torch.distributed.run --nproc_per_node=1 --master-port "$PORT" \
  basicsr/severity_train.py -opt "$CONFIG" --launcher pytorch "${RESUME[@]}"

if [[ "${POST_CACHE:-0}" == "1" && -z "${SMOKE_ITERS:-}" ]]; then
  read -r ROOT_DIR CACHE_OUT < <(python -c "import yaml,sys; o=yaml.safe_load(open(sys.argv[1])); print(o['path']['experiments_root'], o['cache_out'])" "$CONFIG")
  python scripts/sev10d/cache_conditions.py --config "$CONFIG" --out "$CACHE_OUT" \
    --generator "$ROOT_DIR/models/net_g_latest.pth" --extractor "$ROOT_DIR/models/net_extractor_latest.pth"
fi
