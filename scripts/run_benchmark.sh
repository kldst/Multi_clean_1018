#!/usr/bin/env bash
# One benchmark end to end: inference -> network scores -> TTO -> TTO score.
#   OUT=<dir> [CKPT=<checkpoint>] [DEVICE=cuda|cpu] [TRACKER=jct] [LEGACY=1] [PY=python] scripts/run_benchmark.sh dance|singles|chi3d|harmony4d
#   [VIEWS="IOI_01 IOI_03 ..."] (dance / singles camera list; default IOI_01/05/09/13) [INFER_ARGS="..."] (extra inference flags)
# Default = the thesis pipeline: the inference chooses the P people of every frame with Adaptive-K
#   (multismpl.inference.adaptive_k; singles: the one-person rule), TTO fits exactly those (multismpl.tto.run
#   --tracker fixed; stage A ignores a view whose mask area suddenly halves or doubles, --mask-drop 0.5).
#   CHI3D: train/s03; Harmony4D: the fixed views of configs/harmony4d_views.json. Checkpoint:
#   configs/paths.yaml (thesis: joint4v_hard_ep8.pt). Metrics: SMPL-24 (--joints 24; CHI3D also H36M-14, 500 mm gate).
# Scores written to $OUT:
#   eval_network.json   Top-P: per frame top-2 slots + 3D NMS, nearest-GT matching (evaluators' --select top2nms)
#   eval_adaptive_k.json  the Adaptive-K choice without TTO (--select stored)
#   eval_fit.json       Adaptive-K + TTO (CHI3D: also eval_fit_nogate.json; Harmony4D: gated and nogate in one file)
# TRACKER=jct: the older default (top-k slots, 4 mask candidates, Joint Candidate Tracking, then TTO).
# LEGACY=1: the per-dataset trackers of the oldest numbers (dance / chi3d / singles: slot tracker;
#   harmony4d: Joint Candidate Tracking with --up-axis z). JCT / LEGACY score SMPL-22 and use CHI3D s04 and random
#   Harmony4D views, as those numbers did.
# GPU choice is the caller's (CUDA_VISIBLE_DEVICES). CPU: DEVICE=cpu, keep OMP_NUM_THREADS small.
set -euo pipefail
DS=${1:?dataset: dance|singles|chi3d|harmony4d}
H=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}
CK=${CKPT:+--checkpoint $CKPT}               # default: configs/paths.yaml
OUT=${OUT:?set OUT=<output dir>}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)   # absolute: we cd to the repo
DEVICE=${DEVICE:-cuda}
LEGACY=${LEGACY:-0}
TRACKER=${TRACKER:-adaptive-k}
VW=${VIEWS:+--views $VIEWS}
XA=${INFER_ARGS:-}
cd "$H"
run() { echo "$(date '+%F %T') | $*"; "$PY" -W ignore -m "$@" 2>&1 | { grep -vE "Warning|warn\(" || true; }; }

AK=1                                          # 1 = thesis pipeline (Adaptive-K + fixed tracks)
SEL1="--people 1"                               # singles selection flags
EV="--joints 24"; CH="";  H4=""
if [ "$LEGACY" = 1 ]; then
    AK=0; SEL1="--people 1 --select track"; EV="--joints 22"; CH="--subject s04"; H4="--views-json none --select top2"
    CAND="--candidates 0 --select presence"; TTO="--tracker slots --mask-drop 0"
    [ "$DS" = singles ] && CAND="--candidates 0"
    [ "$DS" = chi3d ] && CAND="--candidates 0 --select top2nms"
    [ "$DS" = harmony4d ] && CAND="--candidates 4" && TTO="--tracker candidates --triangulation outlier --up-axis z --up-shift 0.15 --no-prefer-consistent --no-keep-topk-pairs --min-presence-boost 0 --no-reacquire --no-per-person-smooth --mask-drop 0"
elif [ "$TRACKER" = jct ]; then
    AK=0; SEL1="--people 1 --select track"; EV="--joints 22"; CH="--subject s04"; H4="--views-json none --select top2"
    CAND="--candidates 4 --select presence"; TTO="--tracker candidates --triangulation outlier --up-axis body --mask-drop 0"
    [ "$DS" = singles ] && CAND="--candidates 4"
    [ "$DS" = chi3d ] && CAND="--candidates 4 --select top2nms"
    [ "$DS" = harmony4d ] && CAND="--candidates 4"
else
    CAND=""; TTO="--tracker fixed"
fi
# the thesis Harmony4D views (configs/harmony4d_views.json) under JCT / LEGACY too when asked: H4D_VIEWS=thesis
[ "${H4D_VIEWS:-}" = thesis ] && H4="${H4/--views-json none/}"
stored() {  # Adaptive-K without TTO: score the inference's own selection
    if [ "$AK" = 1 ]; then run "$@" --select stored --out "$OUT/eval_adaptive_k.json"; fi
}
case $DS in
  dance)
    run multismpl.inference.mamma $CK --device $DEVICE $CAND $VW $XA --out "$OUT/infer"
    run multismpl.eval.mamma --dataset dance --kind infer $EV --pred-dir "$OUT/infer" --out "$OUT/eval_network.json"
    stored multismpl.eval.mamma --dataset dance --kind infer $EV --pred-dir "$OUT/infer"
    run multismpl.tto.run --infer "$OUT/infer" --out "$OUT/fit" --device $DEVICE $TTO
    run multismpl.eval.mamma --dataset dance --kind fit $EV --pred-dir "$OUT/fit" --out "$OUT/eval_fit.json" ;;
  singles)
    run multismpl.inference.mamma $CK --device $DEVICE --dataset singles $VW $XA \
        $SEL1 $CAND --out "$OUT/infer"
    run multismpl.eval.mamma --dataset singles --kind infer $EV --pred-dir "$OUT/infer" --out "$OUT/eval_network.json"
    stored multismpl.eval.mamma --dataset singles --kind infer $EV --pred-dir "$OUT/infer"
    run multismpl.tto.run --infer "$OUT/infer" --out "$OUT/fit" --device $DEVICE $TTO
    run multismpl.eval.mamma --dataset singles --kind fit $EV --pred-dir "$OUT/fit" --out "$OUT/eval_fit.json" ;;
  chi3d)
    run multismpl.inference.chi3d $CK --device $DEVICE $CH $CAND $XA --out "$OUT/infer"
    run multismpl.eval.chi3d --kind infer $CH $EV --pred-dir "$OUT/infer" --out "$OUT/eval_network.json"
    stored multismpl.eval.chi3d --kind infer $CH $EV --pred-dir "$OUT/infer"
    run multismpl.tto.run --infer "$OUT/infer" --out "$OUT/fit" --device $DEVICE $TTO
    run multismpl.eval.chi3d --kind fit $CH $EV --pred-dir "$OUT/fit" --infer-dir "$OUT/infer" --out "$OUT/eval_fit.json"
    run multismpl.eval.chi3d --kind fit $CH $EV --pred-dir "$OUT/fit" --infer-dir "$OUT/infer" --gate-mm inf --out "$OUT/eval_fit_nogate.json" ;;
  harmony4d)
    run multismpl.inference.harmony4d $CK --device $DEVICE $H4 $CAND $XA --out "$OUT/infer"
    run multismpl.eval.harmony4d --kind infer $EV --pred-dir "$OUT/infer" --out "$OUT/eval_network.json"
    stored multismpl.eval.harmony4d --kind infer $EV --pred-dir "$OUT/infer"
    run multismpl.tto.run --infer "$OUT/infer" --out "$OUT/fit" --device $DEVICE $TTO
    run multismpl.eval.harmony4d --kind fit $EV --pred-dir "$OUT/fit" --infer-dir "$OUT/infer" --out "$OUT/eval_fit.json" ;;
  *) echo "unknown dataset $DS"; exit 1 ;;
esac
echo "$(date '+%F %T') | $DS done -> $OUT"
