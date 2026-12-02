#!/usr/bin/env bash
# Runs the three audits in order. From the repository root:
#     bash examples/run_audit.sh            # uses the GPU for the 20 RQAOA seeds
#     BACKEND=numpy SEEDS=0 bash examples/run_audit.sh   # CPU only, no RQAOA
set -euo pipefail

DISC="GSE1428|Older|Young"
SMALL="GSE9103|Old sedentary|Young sedentary"
LARGE="GSE28422|Pre_Male_Old,Pre_Female_Old|Pre_Male_Young,Pre_Female_Young"
CONSENSUS="HOXB2 FZD1 FZD2 WNT11 GADD45G NDN"
BACKEND="${BACKEND:-cudaq}"
SEEDS="${SEEDS:-20}"
OUT="${OUT:-audit_out}"
mkdir -p "$OUT"

echo "### 0. unit tests"
python -m pytest -q tests/test_audit.py

echo "### 1. metadata of the repeated-biopsy cohort (check the participant detection)"
python examples/run_participant_level.py --disc "$DISC" --val "$LARGE" --inspect | tee "$OUT/inspect.txt" | tail -n 12

echo "### 2. exhaustive landscape"
python examples/run_exhaustive_landscape.py --disc "$DISC" --val "$SMALL" --val "$LARGE" \
    --pool 24 --k 8 --sizes 5 6 7 8 9 \
    --panel "consensus=${CONSENSUS// /,}" \
    --rqaoa-panels "$OUT/rqaoa_panels.json" --rqaoa-seeds "$SEEDS" --backend "$BACKEND" \
    --outdir "$OUT/landscape" | tee "$OUT/landscape.log"

echo "### 3. seed noise or test noise"
PANELS=()
[ -f "$OUT/rqaoa_panels.json" ] && PANELS=(--panels-json "$OUT/rqaoa_panels.json")
SOLVERS="exact sa greedy lasso"
PART="factorial"
if [ ${#PANELS[@]} -gt 0 ]; then PART="both"; fi
if [ "$BACKEND" = "cudaq" ] && [ "$SEEDS" != "0" ]; then SOLVERS="$SOLVERS rqaoa"; fi
python examples/run_noise_decomposition.py --disc "$DISC" --val "$SMALL" --val "$LARGE" \
    --large GSE28422 --small GSE9103 ${PANELS[@]+"${PANELS[@]}"} --part "$PART" \
    --solvers $SOLVERS --backend "$BACKEND" --outdir "$OUT/noise" | tee "$OUT/noise.log"

echo "### 4. participant-level validation of the consensus panel"
python examples/run_participant_level.py --disc "$DISC" --val "$LARGE" --panel $CONSENSUS \
    --outdir "$OUT/participant" | tee "$OUT/participant.log"

echo "Done. Send back: $OUT/landscape.log  $OUT/noise.log  $OUT/participant.log  $OUT/inspect.txt"
