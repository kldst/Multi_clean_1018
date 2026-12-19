#!/usr/bin/env bash
# MAMMA markerless multi-person scenes (no GT; configs/paths.yaml mamma_markerless): inference with Adaptive-K (thesis
# rule) -> TTO of the chosen people. The number of people is read from each sequence name (260216_MultiMama_<N>_...).
#   OUT=<dir> [DEVICE=cuda|cpu] [PY=python] [TRACKER=jct] scripts/run_markerless.sh [sequence ...]   # no sequence = all
# TRACKER=jct: the older pipeline (top-k slots, mask candidates, Joint Candidate Tracking, then TTO).
set -euo pipefail
H=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}
OUT=${OUT:?set OUT=<output dir>}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)   # absolute: we cd to the repo
DEVICE=${DEVICE:-cuda}
SEQ=${*:+--sequences $*}
cd "$H"
SEL="--select adaptive-k --candidates 0"; TTO="--tracker fixed"
[ "${TRACKER:-}" = jct ] && SEL="--select presence --candidates auto" && TTO="--tracker candidates --mask-drop 0"
"$PY" -W ignore -m multismpl.inference.mamma --dataset markerless --people auto $SEL $SEQ \
    --device $DEVICE --out "$OUT/infer"
"$PY" -W ignore -m multismpl.tto.run --infer "$OUT/infer" --out "$OUT/fit" $TTO $SEQ --device $DEVICE
