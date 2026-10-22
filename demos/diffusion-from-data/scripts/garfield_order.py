#!/usr/bin/env python3
"""Is Garfield's W-plane charge asymmetry a property of the geometry or of
the order in which Garfield evaluates things?

    garfield_order.py OUT.json [--jobs 6]

Runs Yichen Li's SBND cell (cell_sbnd_run.gar, -10 kV) in five variants and
records, for every track, the charge induced on each of the 21 readout W
wires (time integral of Garfield's direct plus cross-talk records,
collected electron = +1, same normalisation as garfield-sbnd-v1):

A  baseline       one Garfield process per track (as garfield_sbnd.py)
B  one process    all six tracks in one process, x = 0 -> 1.5 mm
C  reversed       all six tracks in one process, x = 1.5 -> 0 mm
D  rows reversed  one process per track; every row of the cell deck listed
                  right to left (same wire positions, reversed numbering)
E  mirrored       one process per track at x = 0 -> -1.5 mm

If Garfield conserved charge, a track collected on wire 0 would leave on
every other wire X the charge -phi_X(start), a few 1e-4 e, symmetric in X
up to the track's offset.  If A = B = C, nothing is carried from one track
to the next; if D or E flips the asymmetry, it follows the evaluation order
or the geometry respectively.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import garfield_sbnd as G  # noqa: E402

TRACKS = [0.0, 0.3, 0.6, 0.9, 1.2, 1.5]


def reversed_rows(deck):
    """List every row right to left: 'lab N d x0+i*s y V' -> 'lab N d (x0+(N-1)s)-i*s y V',
    and reverse the order of the rows within each plane block."""
    lines = deck.split("\n")
    out, block = [], []
    row = re.compile(r"^(\S+)\s+(\d+)\s+(\S+)\s+(-?[\d.]+)\+i\*([\d.]+)\s+(\S+)\s+(\S+)\s*$")

    def flush():
        for b in reversed(block):
            out.append(b)
        block.clear()
    current_y = None
    for ln in lines:
        m = row.match(ln.strip())
        if m:
            lab, n, d, x0, st, y, v = m.groups()
            n, x0, st = int(n), float(x0), float(st)
            if current_y is not None and y != current_y:
                flush()
            current_y = y
            block.append(f"{lab} {n} {d} {x0 + (n - 1) * st:.4f}-i*{st} {y} {v}")
        else:
            if block:
                flush()
                current_y = None
            out.append(ln)
    if block:
        flush()
    return "\n".join(out)


def signal_block(x_mm, tag):
    xc = (x_mm if abs(x_mm) > 1e-9 else 1e-3) / 10.0
    lines = []
    first = True
    for plane, lab in G.LABELS.items():
        lines.append(f"select {lab}")
        if first:
            lines.append(f"track {xc:.6f} 10 {xc:.6f} 10 fixed-number lines 1")
            lines.append("window 0. 0.1 1000")
            first = False
        lines.append("signal noavalanche nodiffusion noatta noion-tail electron-pulse new")
        lines.append(f'write-signal dataset "{plane}_{tag}.dat" format spice')
    return lines


def deck_for(tracks, rows_reversed=False):
    cell = G.cell_deck(-10000.0)
    if rows_reversed:
        cell = reversed_rows(cell)
    lines = ["&SIGNAL", "opt nocluster-print nocluster-plot", "avalanche fixed 1",
             "int-par int-acc 1e-9 max-step 0.1", "", "area -2.0 -.2 2.0 10.4"]
    for k, x in enumerate(tracks):
        lines += signal_block(x, f"t{k}")
    lines += ["&DRIFT", "drift track", ""]
    return G.gas_deck() + cell + "\n".join(lines) + "\n&STOP\n"


def run(job):
    name, tracks, rows_rev, work = job
    d = Path(work) / name
    d.mkdir(parents=True, exist_ok=True)
    shutil.copytree(G.BUILD / "gas_file", d / "gas_file", dirs_exist_ok=True)
    deck = deck_for(tracks, rows_rev)
    (d / "deck.gar").write_text(deck)
    r = subprocess.run(["apptainer", "run", G.SIF, "garfield-9", "-batch"], input=deck, text=True,
                       capture_output=True, cwd=d)
    (d / "log.txt").write_text(r.stdout + r.stderr)
    res = {}
    for k, x in enumerate(tracks):
        f = d / f"Y_t{k}.dat"
        if not f.exists():
            raise RuntimeError(f"no {f}; see {d / 'log.txt'}")
        q = {}
        for title, wx, v in G.parse(f):
            q[round(wx, 2)] = q.get(round(wx, 2), 0.0) + float(np.sum(v))
        # charge in e, collected electron = +1 (garfield-sbnd-v1 normalisation)
        res[f"{x:+.2f}"] = {f"{wx:+.1f}": -G.SCALE * s * 100.0 for wx, s in q.items()}
    return name, res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--keep", default=None)
    a = ap.parse_args()
    work = a.keep or tempfile.mkdtemp(prefix="gforder-", dir=str(Path.home() / "tmp"))
    jobs = []
    for k, x in enumerate(TRACKS):
        jobs.append((f"A_t{k}", [x], False, work))
        jobs.append((f"D_t{k}", [x], True, work))
        jobs.append((f"E_t{k}", [-x], False, work))
    jobs.append(("B", TRACKS, False, work))
    jobs.append(("C", TRACKS[::-1], False, work))
    with ProcessPoolExecutor(a.jobs) as ex:
        results = dict(ex.map(run, jobs))
    out = {"A": {}, "B": results["B"], "C": results["C"], "D": {}, "E": {}}
    for k in range(len(TRACKS)):
        out["A"].update(results[f"A_t{k}"])
        out["D"].update(results[f"D_t{k}"])
        out["E"].update(results[f"E_t{k}"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    if not a.keep:
        shutil.rmtree(work)
    # summary: per track, charge on wires -3, 0, +3 mm and the left/right sums
    for var in "ABCDE":
        print(f"== {var}")
        for xs, q in sorted(out[var].items(), key=lambda kv: abs(float(kv[0]))):
            ws = {float(k): v for k, v in q.items()}
            left = sum(v for k, v in ws.items() if k < -0.01)
            right = sum(v for k, v in ws.items() if k > 0.01)
            print(f"  track {xs}: Q(-3) {ws[-3.0]:+.5f}  Q(0) {ws[0.0]:+.5f}  Q(+3) {ws[3.0]:+.5f}   "
                  f"sum left {left:+.5f}  sum right {right:+.5f}  total {sum(ws.values()):+.5f}")


if __name__ == "__main__":
    main()
