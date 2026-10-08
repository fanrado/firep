#!/bin/bash
# Train, sample and plot the weighting potential of the central wire of every
# plane, using the 21-wire-per-plane geometry.
#
#   scripts/weighting-all.sh [STEPS] [OUTDIR] [PLANE ...]
#
# Produces, for each plane P in u v w:
#   OUTDIR/weight-P.pt          trained checkpoint
#   OUTDIR/weight-P.npz         full-domain grid (841 x 441)
#   OUTDIR/weight-P-zoom.npz    near-plane grid, same window for all three
#   OUTDIR/weight-P.png         full-domain potential map
#   OUTDIR/weight-P-zoom.png    near-plane potential map, equal aspect
set -euo pipefail
cd "$(dirname "$0")/.."

STEPS=${1:-6000}
OUT=${2:-runs}
shift 2 2>/dev/null || true
PLANES=("${@:-u v w}")
[ $# -eq 0 ] && PLANES=(u v w)
CFG=examples/weighting-2d-21wire.yaml
FIREP=${FIREP:-.venv/bin/firep}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$(mktemp -d)}

# A single window for all three planes, so the maps are directly comparable:
# it spans 5 pitches either side of the sensing wire and all three rows.
ZOOM_X="-12.5 12.5"
ZOOM_Y="-2 16"

mkdir -p "$OUT"

for plane in "${PLANES[@]}"; do
    echo "=== $plane ==="
    $FIREP train -c $CFG --steps "$STEPS" \
        --set problem.weighting.electrode=$plane \
        --set train.log_every=1000 \
        -o "$OUT/weight-$plane.pt" 2>&1 | tee "$OUT/weight-$plane.train.log" | grep -E "^(step|warm|baseline|wrote)"

    $FIREP sample "$OUT/weight-$plane.pt" -o "$OUT/weight-$plane.npz"
    $FIREP sample "$OUT/weight-$plane.pt" -o "$OUT/weight-$plane-zoom.npz" \
        --nx 501 --ny 361 --xlim $ZOOM_X --ylim $ZOOM_Y

    $FIREP plot "$OUT/weight-$plane.npz" -o "$OUT/weight-$plane.png" \
        --contours 25 --figsize 9 6 \
        --title "weighting potential, central $plane wire (full domain)"
    $FIREP plot "$OUT/weight-$plane-zoom.npz" -o "$OUT/weight-$plane-zoom.png" \
        --contours 40 --equal --figsize 9 6 \
        --title "weighting potential, central $plane wire"
done
echo "done: $OUT/weight-{u,v,w}{,-zoom}.{npz,png}"
