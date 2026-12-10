#!/bin/bash
# Pixel readout from a YAML configuration: drift and weighting solves, electron
# paths over one pixel cell, and the currents induced on the centre pixel.
#
#   scripts/run-pixel.sh                                  # LArPix-v2a (examples/pixel-larpix-v2a.yaml)
#   scripts/run-pixel.sh my-chip.yaml                     # into runs/pixel/<name from the yaml>
#   scripts/run-pixel.sh my-chip.yaml runs/pixel/test1    # into a chosen directory
#   DEVICE=cuda:1 scripts/run-pixel.sh my-chip.yaml       # pick the GPU
#   STEPS="solve paths" scripts/run-pixel.sh my-chip.yaml # a subset of the steps
#   STEPS=table scripts/run-pixel.sh my-chip.yaml         # only rewrite the array
#   FORCE=1 scripts/run-pixel.sh my-chip.yaml             # redo even matching saved outputs
#   SET="chip.pitch=4.0 drift.field=1000" scripts/run-pixel.sh my-chip.yaml
#
# The YAML keys and conventions are documented in src/firep/pixel_config.py.
# The weighting domain is numerics.weighting_pads pixels per side (default 5).
#
# Outputs in OUT:
#   pixel-config.yaml   the fully expanded configuration
#   drift.pt            drift-cell potential (firep export tred-pixel reads it)
#   weighting<N>.pt     N x N weighting potential, centre pixel at 1
#   paths.pt            electron paths over one cell
#   currents.npz        I (e/us), Q (e), on, launches, t, t_current
#   induced_current_e_per_us.npy   (625, ticks-1) in e/us for 5 x 5: the layout of
#                       pochoir's current/induced_current and fr_*.npy (those are in
#                       e/ns: x 1000 to compare); rows x-major,
#                       so reshape(25, 25, -1) gives the impact positions
#   response_<name>_<N>x<N>pixel_tred.npz   the same currents in the format of the
#                       NDLar response files (response (n, n, ticks-1) e/us,
#                       drift_length and bin_size in cm, time_tick in us, npath)
#   run.log             everything printed, with the time each step took
#
# A step whose saved output was made with the same settings is skipped, so a
# rerun after changing only the temperature retraces the paths and recomputes
# the currents without solving the fields again.  Expect ~1 min (drift solve)
# and ~5 min (5 x 5 weighting solve) on one RTX 4090 for LArPix-v2a.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD

CONFIG=${1:-examples/pixel-larpix-v2a.yaml}
[ -f "$CONFIG" ] || { echo "no such config: $CONFIG" >&2; exit 1; }
PY=${PY:-/nfs/data/1/rrazakami/work/pochoir/env/bin/python}
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
FIREP=("$PY" -m firep.cli)
STEPS=${STEPS:-solve paths currents table}
THREADS=${THREADS:-16}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$REPO/.mplconfig}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
[ -n "${DEVICE:-}" ] && export FIREP_DEVICE=$DEVICE

OPTS=(-c "$CONFIG")
for kv in ${SET:-}; do OPTS+=(-s "$kv"); done
FLAGS=()
[ "${FORCE:-0}" = 1 ] && FLAGS+=(--force)

NAME=$("${FIREP[@]}" pixel config "${OPTS[@]}" | sed -n 's/^name: *//p')
OUT=${2:-runs/pixel/$NAME}
mkdir -p "$OUT" "$MPLCONFIGDIR"
exec > >(tee -a "$OUT/run.log") 2>&1

say() { echo; echo "=== $* ($(date '+%F %T')) ==="; }
timed() {
    local t0=$SECONDS
    "$@"
    echo "--- $(( SECONDS - t0 )) s"
}

say "configuration $CONFIG -> $OUT"
"${FIREP[@]}" pixel describe "${OPTS[@]}"

for step in $STEPS; do
    case $step in
        solve)    say "field solves (drift, weighting)"
                  timed "${FIREP[@]}" pixel solve "${OPTS[@]}" -o "$OUT" "${FLAGS[@]}" ;;
        paths)    say "electron paths"
                  timed "${FIREP[@]}" pixel paths "${OPTS[@]}" -o "$OUT" "${FLAGS[@]}" ;;
        currents) say "induced currents"
                  timed "${FIREP[@]}" pixel currents "${OPTS[@]}" -o "$OUT" ;;
        table)    say "array in pochoir's layout"
                  timed "${FIREP[@]}" pixel table "${OPTS[@]}" -o "$OUT" ;;
        *) echo "unknown step '$step' (use solve, paths, currents, table)" >&2; exit 1 ;;
    esac
done
say "done: $OUT"
