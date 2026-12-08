#!/bin/bash
# Pre-launch diagnostics (before the 256-crop / CutMix / FFT Stage 3 arms), for the new server.
#
#   bias       co-occurrence severity bias on Stream B val (labels!) + CDD-11 test drift table      ~1-1.5 h
#              needs sev10d_v1/data/{manifests,maps}/val.jsonl, data/maps/map_edges.json and the val packs
#              (data/packs/val_*.pack, data/maps/packs/val_*.pack: ~2.5 GB) under the remapped root
#   bands      where the error is: dc / low / mid / high-frequency MSE shares + the part a global affine colour
#              fit could remove, per setting, for S0 and S1 at $ITER                                   ~2-3 h (2 evals)
#   composite  build the same-scene composite test (10 pairs x 100 scenes, CPU) + analyzer localization check
#              + S0 / S1 / S1-flat on it (1,000 images each; does the map help where it varies?)   ~2 h
#   tiles      tile-128 with plain-average vs seam-free Hann blending (S0; the full-image S0 eval is re-used if
#              s0_enctap_vector_${K}.json exists): is the tile loss blending or context?             ~2.5 h
# usage (repo root; export SEV10D_REMAP=...; source "$SEV10D_ENV"):
#   CUDA_VISIBLE_DEVICES=0 bash scripts/sev10d/run_prelaunch_tests.sh bias
#   CUDA_VISIBLE_DEVICES=1 bash scripts/sev10d/run_prelaunch_tests.sh bands
#   CUDA_VISIBLE_DEVICES=2 bash scripts/sev10d/run_prelaunch_tests.sh composite
#   CUDA_VISIBLE_DEVICES=3 bash scripts/sev10d/run_prelaunch_tests.sh tiles
#   bash scripts/sev10d/run_prelaunch_tests.sh report        # print every finished result again
# Results that exist are skipped, so a section can be re-run after an interruption.
set -euo pipefail
cd "$(dirname "$0")/../.."

ITER=${ITER:-100000}
K=$((ITER / 1000))k
E=/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models
X=/scratch/p26cs0003/krish/sevdcpt/experiments
OUT=/scratch/p26cs0003/krish/sevdcpt/eval
S0=$X/SevFull_PlanB_Restormer_S0_EncTapVector_500k/models/net_g_${ITER}.pth
S1=$X/SevFull_PlanB_Restormer_S1_EncTapMap_500k/models/net_g_${ITER}.pth
COMPOSITE=/scratch/p26cs0003/krish/datasets/CDD11/test_composite
ANALYSIS=/scratch/p26cs0003/krish/analysis
R() { python -c "import sys; sys.path.insert(0, '.'); from sev10d.pack import remap; print(remap('$1'))"; }
OUT_L=$(R $OUT); ANALYSIS_L=$(R $ANALYSIS); COMPOSITE_L=$(R $COMPOSITE)
COMMON=(--mode full --backbone restormer --num_types 10 --analysis_config options/sev10d/stage2_cdd_restormer_enctap.yml
        --generator $E/net_g_latest.pth --extractor $E/net_extractor_latest.pth --out_dir $OUT)

ev() {   # ev <tag> <ckpt> [extra args...]: one full evaluation, skipped if its JSON exists
    local tag=$1 ckpt=$2; shift 2
    if [ -f "$OUT_L/$tag.json" ]; then echo "== $tag exists, skipping"; return; fi
    [ -f "$(R "$ckpt")" ] || { echo "!! missing checkpoint $ckpt"; return 1; }
    echo "== $tag ($(date))"
    python scripts/evaluate_cdd11_full.py "${COMMON[@]}" --ckpt "$ckpt" --tag "$tag" "$@"
}
pair() { [ -f "$OUT_L/$1.json" ] && [ -f "$OUT_L/$2.json" ] && python scripts/paired_compare.py "$OUT_L/$1.json" "$OUT_L/$2.json" && echo; }
bands_table() { python - "$OUT_L/$1.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"\n== error bands: {d['tag']}  (share of MSE; affine = removable by a per-image affine colour fit)")
print(f"{'setting':15s} {'dc':>6s} {'low':>6s} {'mid':>6s} {'high':>6s} {'affine':>7s} {'dB':>6s}")
for g, b in d["error_bands"].items():
    print(f"{g:15s} " + " ".join(f"{100 * b['share_' + k]:5.1f}%" for k in ("dc", "low", "mid", "high"))
          + f" {100 * b['share_affine_fixable']:6.1f}% {b['psnr_gain_if_affine_fixed']:+6.2f}")
EOF
}

section=${1:-help}
case $section in
bias)
    python scripts/sev10d/severity_bias_table.py --tag enctap_stage2 --out $ANALYSIS/severity_bias
    ;;
bands)
    ev s0_enctap_vector_${K}_bands "$S0" --error_bands && bands_table s0_enctap_vector_${K}_bands
    ev s1_enctap_map_${K}_bands "$S1" --map --error_bands && bands_table s1_enctap_map_${K}_bands
    ;;
composite)
    [ -f "$COMPOSITE_L/manifest.jsonl" ] || python scripts/sev10d/cdd_composites.py build --out $COMPOSITE
    [ -f "$ANALYSIS_L/composites/composite_localization.json" ] || \
        python scripts/sev10d/cdd_composites.py check --out $COMPOSITE --analysis_out $ANALYSIS/composites
    M=(--manifest $COMPOSITE/manifest.jsonl)
    ev comp_s0_enctap_vector_${K} "$S0" "${M[@]}"
    ev comp_s1_enctap_map_${K} "$S1" --map "${M[@]}"
    ev comp_s1_enctap_map_${K}_flat "$S1" --map --map_mode flat "${M[@]}"
    pair comp_s1_enctap_map_${K} comp_s1_enctap_map_${K}_flat    # map layout, where degradation varies
    pair comp_s1_enctap_map_${K} comp_s0_enctap_vector_${K}      # S1 vs S0 on composites
    ;;
tiles)
    ev s0_enctap_vector_${K} "$S0"
    ev s0_enctap_vector_${K}_tile128_mean "$S0" --tile 128 --tile_overlap 32 --tile_blend mean
    ev s0_enctap_vector_${K}_tile128_hann "$S0" --tile 128 --tile_overlap 32 --tile_blend hann
    pair s0_enctap_vector_${K}_tile128_hann s0_enctap_vector_${K}_tile128_mean   # blending effect alone
    pair s0_enctap_vector_${K}_tile128_hann s0_enctap_vector_${K}                # context effect, seam-free
    ;;
report)
    [ -f "$ANALYSIS_L/severity_bias/enctap_stage2.json" ] && echo "bias: $ANALYSIS_L/severity_bias/enctap_stage2.json"
    for t in s0_enctap_vector_${K}_bands s1_enctap_map_${K}_bands; do [ -f "$OUT_L/$t.json" ] && bands_table $t; done
    [ -f "$ANALYSIS_L/composites/composite_localization.json" ] && cat "$ANALYSIS_L/composites/composite_localization.json"
    pair comp_s1_enctap_map_${K} comp_s1_enctap_map_${K}_flat || true
    pair comp_s1_enctap_map_${K} comp_s0_enctap_vector_${K} || true
    pair s0_enctap_vector_${K}_tile128_hann s0_enctap_vector_${K}_tile128_mean || true
    pair s0_enctap_vector_${K}_tile128_hann s0_enctap_vector_${K} || true
    ;;
*)
    sed -n 2,22p "$0"; exit 1
    ;;
esac
