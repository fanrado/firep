#!/bin/bash
# The whole pipeline, timed, with the four independent solves run concurrently.
#
#   scripts/run-all.sh                 # full run into runs/ and docs/
#   STEPS_DRIFT=200 STEPS_WEIGHT=100 scripts/run-all.sh    # a quick smoke test
#
# Every step appends one JSON record to $OUT/perf.jsonl (see firep.perf); the
# table in the technical note is generated from that file at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD

OUT=${OUT:-runs}
FIGDIR=${FIGDIR:-docs/figs}
STEPS_DRIFT=${STEPS_DRIFT:-20000}
STEPS_WEIGHT=${STEPS_WEIGHT:-6000}
THREADS=${THREADS:-8}
FIREP=${FIREP:-$REPO/.venv/bin/firep}
PY=${PY:-$REPO/.venv/bin/python}
WCFG=examples/weighting-2d-21wire.yaml

export MPLCONFIGDIR=${MPLCONFIGDIR:-$REPO/.mplconfig}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
mkdir -p "$OUT" "$FIGDIR" "$MPLCONFIGDIR"
OUT=$(cd "$OUT" && pwd)
FIGDIR=$(cd "$FIGDIR" && pwd)
export FIREP_PERF="$OUT/perf.jsonl"
rm -f "$FIREP_PERF"
$PY -c "from firep import perf; perf.write(perf.host())"

say() { echo; echo "=== $* ==="; }

# -- 1. the four solves, concurrently ---------------------------------------
say "training: 1 drift + 3 weighting, concurrently, $THREADS threads each"
t0=$SECONDS
(
  $FIREP train -c examples/drift-2d-3plane.yaml --steps "$STEPS_DRIFT" \
      -o "$OUT/drift.pt" > "$OUT/drift.train.log" 2>&1
) &
for plane in u v w; do
  (
    $FIREP train -c $WCFG --steps "$STEPS_WEIGHT" \
        --set problem.weighting.electrode=$plane --set train.log_every=1000 \
        -o "$OUT/weight-$plane.pt" > "$OUT/weight-$plane.train.log" 2>&1
  ) &
done
wait
STAGE=$((SECONDS - t0))
$PY - "$STAGE" <<'PYEOF'
import sys
from firep import perf
perf.write({"name": "training, 4 concurrent solves", "kind": "stage",
            "wall_s": float(sys.argv[1]), "cpu_s": 0.0, "rss_mb": 0.0,
            "threads": 0, "detail": {}, "started": 0.0})
PYEOF
echo "concurrent training stage: ${STAGE} s"
grep -h "^wrote" "$OUT"/*.train.log

# -- 2. analytic-only weighting models (no training; used for the response) --
say "analytic weighting checkpoints"
for plane in u v w; do
  $FIREP train -c $WCFG --steps 0 --set model.final_init_scale=0 \
      --set problem.weighting.electrode=$plane \
      -o "$OUT/weight-$plane-analytic.pt" -q &
done
wait

# -- 3. grids for the maps --------------------------------------------------
say "sampling grids"
$FIREP sample "$OUT/drift.pt" -o "$OUT/drift.npz" &
$FIREP sample "$OUT/drift.pt" -o "$OUT/drift-zoom.npz" \
    --nx 401 --ny 401 --xlim -2.5 2.5 --ylim -2 8 &
for plane in u v w; do
  $FIREP sample "$OUT/weight-$plane.pt" -o "$OUT/weight-$plane.npz" &
  $FIREP sample "$OUT/weight-$plane.pt" -o "$OUT/weight-$plane-zoom.npz" \
      --nx 501 --ny 361 --xlim -12.5 12.5 --ylim -2 16 &
done
wait

# -- 4. response, table, signal --------------------------------------------
say "field response"
$FIREP response -d "$OUT/drift.pt" \
    -w "$OUT/weight-u-analytic.pt" -w "$OUT/weight-v-analytic.pt" \
    -w "$OUT/weight-w-analytic.pt" -o "$OUT/response.npz" \
    > "$OUT/response.log" 2>&1
tail -3 "$OUT/response.log"
$FIREP response-table "$OUT/response.npz" -o "$OUT/response-table.npz"

say "signal"
$FIREP signal -r "$OUT/response.npz" -o "$OUT/signal.npz" \
    --drift 1000 --length 60 --angle 45 --per-mm 5000 --step 0.1 \
    > "$OUT/signal.log" 2>&1
tail -2 "$OUT/signal.log"

# -- 5. figures and the note ------------------------------------------------
say "figures"
$PY scripts/make_figs.py "$OUT" "$FIGDIR" | tail -2

say "document"
cd docs
$PY -m firep.perf --name "LaTeX (2 passes)" --kind doc -- \
    bash -c 'pdflatex -interaction=nonstopmode siren-for-lartpc.tex >/dev/null &&
             pdflatex -interaction=nonstopmode siren-for-lartpc.tex >/dev/null'
cd "$REPO"
$PY scripts/perf_table.py "$OUT/perf.jsonl" "$FIGDIR/perf.tex"
cd docs && pdflatex -interaction=nonstopmode siren-for-lartpc.tex >/dev/null
cd "$REPO"

say "done"
$PY -c "
from firep import perf
rs = perf.load('$OUT/perf.jsonl')
w = sum(r['wall_s'] for r in rs if r['kind'] not in ('host','stage'))
c = sum(r['cpu_s'] for r in rs if r['kind'] not in ('host','stage'))
print(f'{len(rs)} records, {w/60:.1f} min of step wall time, {c/60:.1f} min of CPU')
"
