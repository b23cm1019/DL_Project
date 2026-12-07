#!/bin/bash
# S1 (EncTap map, per-pixel FiLM) map-path diagnostic on the full CDD-11 test (2,200 images), for the new server.
#
#   full     the normal S1 evaluation (re-used if <out_dir>/<tag>.json already exists)
#   flat     map embedding averaged over the image's cells: same global content, no spatial layout
#   shuffle  cells permuted with a fixed seed: same cell values, wrong layout
#   none     map path off: only the global (image-vector) FiLM
#
# Reading the paired differences (printed at the end):
#   full - none     total contribution of the map path
#   full - flat     contribution of the map's SPATIAL variation
#   flat - none     contribution of the map path's global part (cell mean + learned conv biases)
#   full - shuffle  whether the layout matters (cells in the right place)
#
# usage (from the repo root, after `export SEV10D_REMAP=...; source "$SEV10D_ENV"`):
#   bash scripts/sev10d/run_map_mode_evals.sh                      # all four modes in sequence on one GPU (~1-1.5 h each)
#   ITER=200000 bash scripts/sev10d/run_map_mode_evals.sh          # another S1 checkpoint
#   CUDA_VISIBLE_DEVICES=1 bash scripts/sev10d/run_map_mode_evals.sh flat   # one mode; run others on other GPUs in parallel
#   bash scripts/sev10d/run_map_mode_evals.sh compare              # only print the paired comparisons
set -euo pipefail
cd "$(dirname "$0")/../.."

ITER=${ITER:-100000}
E=/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models
X=/scratch/p26cs0003/krish/sevdcpt/experiments
OUT=/scratch/p26cs0003/krish/sevdcpt/eval
CKPT=$X/SevFull_PlanB_Restormer_S1_EncTapMap_500k/models/net_g_${ITER}.pth
BASE=s1_enctap_map_$((ITER / 1000))k
OUT_LOCAL=$(python -c "import sys; sys.path.insert(0, '.'); from sev10d.pack import remap; print(remap('$OUT'))")

MODES=("$@")
[ ${#MODES[@]} -eq 0 ] && MODES=(full flat shuffle none)

for mode in "${MODES[@]}"; do
    [ "$mode" = compare ] && continue
    tag=$BASE; [ "$mode" != full ] && tag=${BASE}_${mode}
    if [ -f "$OUT_LOCAL/$tag.json" ]; then
        echo "== $tag exists, skipping"; continue
    fi
    echo "== $tag ($(date))"
    python scripts/evaluate_cdd11_full.py --mode full --backbone restormer --num_types 10 \
        --analysis_config options/sev10d/stage2_cdd_restormer_enctap.yml \
        --generator $E/net_g_latest.pth --extractor $E/net_extractor_latest.pth --out_dir $OUT \
        --map --map_mode "$mode" --ckpt "$CKPT" --tag "$tag"
done

echo "== paired comparisons ($(date))"
for pair in "$BASE ${BASE}_none" "$BASE ${BASE}_flat" "${BASE}_flat ${BASE}_none" "$BASE ${BASE}_shuffle"; do
    set -- $pair
    if [ -f "$OUT_LOCAL/$1.json" ] && [ -f "$OUT_LOCAL/$2.json" ]; then
        python scripts/paired_compare.py "$OUT_LOCAL/$1.json" "$OUT_LOCAL/$2.json"; echo
    else
        echo "-- $1 vs $2: waiting for both evaluations"
    fi
done
