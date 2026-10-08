#!/bin/bash
# ProtoDUNE-SP (four wire planes G, U, V, W between cathode and mesh): drift and
# weighting solves, maps, field response, and the comparison with Garfield.
#
#   scripts/run-pdsp.sh                     # into runs/pdsp
#   STEPS_DRIFT=0 scripts/run-pdsp.sh       # analytic drift solve only (seconds)
#   GARFIELD=/path/dune-garfield-1d565.json.bz2 scripts/run-pdsp.sh
#   REUSE=1 scripts/run-pdsp.sh             # keep an existing OUT/drift.pt
#   DIRECT=0 scripts/run-pdsp.sh            # skip learning the response directly
#
# The last stage learns the same response directly from the transport equation
# (firep learn-response, technical note Sec. 15.4) and compares it with the
# traced one.  It wants a GPU: ~20 min on one RTX 4090 at the default settings.
#
# The weighting solves are the analytic basis alone: training them buys nothing
# (see the README).  The drift solve is trained unless STEPS_DRIFT=0.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD

OUT=${OUT:-runs/pdsp}
STEPS_DRIFT=${STEPS_DRIFT:-20000}
THREADS=${THREADS:-16}
FIREP=${FIREP:-$REPO/.venv/bin/firep}
PY=${PY:-$REPO/.venv/bin/python}
DCFG=examples/drift-2d-pdsp.yaml
WCFG=examples/weighting-2d-pdsp.yaml
GARFIELD=${GARFIELD:-}
DIRECT=${DIRECT:-1}
DIRECT_DEVICE=${DIRECT_DEVICE:-auto}

export MPLCONFIGDIR=${MPLCONFIGDIR:-$REPO/.mplconfig}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
mkdir -p "$OUT" "$MPLCONFIGDIR"

say() { echo; echo "=== $* ==="; }

say "bias"
$FIREP bias -c $DCFG | tee "$OUT/bias.txt"

say "solves"
if [ -n "${REUSE:-}" ] && [ -f "$OUT/drift.pt" ]; then
    echo "reusing $OUT/drift.pt"
elif [ "$STEPS_DRIFT" -gt 0 ]; then
    $FIREP train -c $DCFG --steps "$STEPS_DRIFT" -o "$OUT/drift.pt" \
        > "$OUT/drift.train.log" 2>&1 &
else
    $FIREP train -c $DCFG --steps 0 --set model.final_init_scale=0 \
        -o "$OUT/drift.pt" > "$OUT/drift.train.log" 2>&1 &
fi
for p in u v w; do
    $FIREP train -c $WCFG --steps 0 --set model.final_init_scale=0 \
        --set problem.weighting.electrode=$p -o "$OUT/weight-$p.pt" -q &
done
wait
$FIREP check "$OUT/drift.pt" | tee "$OUT/drift.check.txt"
$FIREP verify "$OUT/drift.pt" | tee "$OUT/drift.verify.txt"

say "drift: transparency by tracing"
$FIREP drift "$OUT/drift.pt" -n 200 -o "$OUT/drift-paths.png" --ylim -5 25 \
    | tee "$OUT/drift.trace.txt"

say "maps"
$FIREP sample "$OUT/drift.pt" -o "$OUT/drift.npz"
$FIREP sample "$OUT/drift.pt" -o "$OUT/drift-zoom.npz" \
    --nx 601 --ny 601 --xlim -7.065 7.065 --ylim -4.79 19
for p in u v w; do
    $FIREP sample "$OUT/weight-$p.pt" -o "$OUT/weight-$p.npz" &
    $FIREP sample "$OUT/weight-$p.pt" -o "$OUT/weight-$p-zoom.npz" \
        --nx 601 --ny 401 --xlim -11.775 11.775 --ylim -4.79 19 &
done
wait
$FIREP plot "$OUT/drift.npz" -o "$OUT/drift-potential.png" --contours 30 \
    --drift 11 --figsize 5 8 --title "PDSP drift potential"
$FIREP plot "$OUT/drift-zoom.npz" -o "$OUT/drift-zoom.png" --contours 40 \
    --streamlines 1.5 --equal --figsize 6.5 8 \
    --title "PDSP drift potential near the wires"
$FIREP plot "$OUT/drift-zoom.npz" -o "$OUT/drift-emag.png" -f emag --log \
    --streamlines 1.5 --equal --figsize 6.5 8 --title "PDSP |E| near the wires"
for p in u v w; do
    $FIREP plot "$OUT/weight-$p.npz" -o "$OUT/weight-$p.png" --contours 25 \
        --log --figsize 9 8 \
        --title "PDSP weighting potential, central $p wire (full domain)"
    $FIREP plot "$OUT/weight-$p-zoom.npz" -o "$OUT/weight-$p-zoom.png" \
        --contours 40 --equal --figsize 8 5.5 \
        --title "PDSP weighting potential, central $p wire"
done

say "field response"
W="-w $OUT/weight-u.pt -w $OUT/weight-v.pt -w $OUT/weight-w.pt"
$FIREP response -c $DCFG -d "$OUT/drift.pt" $W -o "$OUT/response.npz" \
    | tee "$OUT/response.log"
$FIREP response -c $DCFG -d "$OUT/drift.pt" $W --y-start 100 \
    -o "$OUT/response-y100.npz" > "$OUT/response-y100.log"

say "response figures and Garfield comparison"
$PY scripts/pdsp_figs.py "$OUT" $GARFIELD

if [ "$DIRECT" != 0 ]; then
    say "field response, learned directly from the transport equation"
    $FIREP learn-response -c $DCFG -d "$OUT/drift.pt" $W --device "$DIRECT_DEVICE" \
        --set direct.log_every=5000 -o "$OUT/direct.pt" > "$OUT/direct.train.log" 2>&1
    tail -n 2 "$OUT/direct.train.log"
    # Both on the 11-impact grid, whose centred half-steps avoid the two
    # stagnation lines x = 0 and x = p/2.
    $FIREP response -c $DCFG -d "$OUT/drift.pt" $W --impacts 11 \
        -o "$OUT/response-traced.npz" > "$OUT/response-traced.log"
    $FIREP direct-response -c $DCFG "$OUT/direct.pt" --impacts 11 \
        -o "$OUT/response-direct.npz" | tee "$OUT/response-direct.log"
    $PY scripts/pdsp_direct_figs.py "$OUT"
fi
