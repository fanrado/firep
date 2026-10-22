#!/usr/bin/env python3
"""Run Yichen Li's SBND Garfield cell at another cathode voltage and write a
Wire-Cell field-response file.

    garfield_sbnd.py OUT.json.bz2 --cathode-volts V [--jobs 6] [--keep DIR]
    garfield_sbnd.py OUT.json.bz2 --drift-field E   (V/cm, solved for V)
    garfield_sbnd.py OUT.json.bz2 --run NAME        (an SBND run, sbnd.RUNS)
    ... [--tracks 0:1.5:0.05]                       (start positions, mm)

The deck is cell_sbnd_run.gar (2022-04-15, the cell behind wire-cell-data
garfield-sbnd-v1) with only the cathode plane's voltage changed, run with
her gas deck and drift-velocity table (gas_file/table_89k.txt) and her
signal settings (signal_sbnd_run.gar): one electron per track starting
10 cm above W at x = 0, 0.3, ..., 1.5 mm, signals of the 21 readout wires of
each plane, 0.1 us bins.  Garfield runs in its apptainer image
(GARFIELD_SIF, default ~/tmp/garfield-sl7.sif), one process per track.

The per-wire signal is Garfield's "Direct signal" (non-zero only on the
collecting wire) plus its "Cross-talk" record.  Paths are written as
Wire-Cell expects: pitch position = wire x - track x, current scaled by the
same factor that maps Yichen's 2022 outputs onto garfield-sbnd-v1 exactly
(3056.19: uA to Wire-Cell units divided by Garfield's ~2.042 e per electron).
The file also records, per track, which plane collected the electron.

``--drift-field`` picks the cathode voltage that gives this field in the
cell's drift region, from firep's plane-averaged solution of the cell
(the field is linear in the cathode voltage).  ``--run`` uses the drift
field firep solves for that SBND run; the nominal run keeps the original
-10 kV (495.9 V/cm in the cell against 496.6 V/cm solved for SBND), so its
output is garfield-sbnd-v1 itself.  ``--tracks lo:hi:step`` replaces the
six standard start positions, e.g. for a landing study.
"""
import argparse
import bz2
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbnd  # noqa: E402

BUILD = Path("/nfs/data/1/bviren/garfield-yichen/yichen/garfield-build")
SIF = os.environ.get("GARFIELD_SIF", str(Path.home() / "tmp/garfield-sl7.sif"))
SCALE = 3056.1851877950417          # garfield_provenance.py, exact on all 378 paths
TRACKS_MM = [0.0, 0.3, 0.6, 0.9, 1.2, 1.5]
LABELS = {"Y": "a", "V": "h", "U": "x"}          # readout rows of cell_sbnd_run.gar
WIRE = re.compile(r"Wire\s+(\d+) with label (\S+) at \(x,y\)=\(([-\d.E+]+),([-\d.E+]+)\)")
NUM = re.compile(r"[-+]?\d\.\d+E[-+]\d+")


def cell_deck(volts):
    deck = (BUILD / "cell_sbnd_run.gar").read_text()
    old = "plane y=20.4 v=-10000 label p1"
    assert old in deck
    return deck.replace(old, f"plane y=20.4 v={volts:.3f} label p1")


def gas_deck():
    """Her gas deck as is; its ./gas_file/ tables are copied next to each
    job (the container does not see /nfs)."""
    return (BUILD / "gas.gar").read_text()


def signal_deck(x_mm):
    xc = max(x_mm, 1e-3) / 10.0                      # cm; 0 -> 0.0001 cm as in her deck
    lines = ["&SIGNAL", "opt nocluster-print nocluster-plot", "avalanche fixed 1",
             "int-par int-acc 1e-9 max-step 0.1", "", "area -2.0 -.2 2.0 10.4"]
    first = True
    for plane, lab in LABELS.items():
        lines.append(f"select {lab}")
        if first:
            lines.append(f"track {xc:.6f} 10 {xc:.6f} 10 fixed-number lines 1")
            lines.append("window 0. 0.1 1000")
            first = False
        lines.append("signal noavalanche nodiffusion noatta noion-tail electron-pulse new")
        lines.append(f'write-signal dataset "{plane}.dat" format spice')
    lines += ["&DRIFT", "drift track", ""]
    return "\n".join(lines) + "\n"


def parse(path):
    """[(title, wire_x_mm, values)] from a Garfield SPICE file."""
    out, cur = [], None
    for line in open(path, errors="replace"):
        if line.startswith("%") and "SIGNAL" in line:
            if cur:
                out.append(cur)
            cur = [line, None, []]
            continue
        if cur is None:
            continue
        m = WIRE.search(line)
        if m:
            cur[1] = float(m.group(3)) * 10.0
        elif line.startswith(" +"):
            nums = NUM.findall(line)
            if len(nums) == 2:
                cur[2].append(float(nums[1]))
    if cur:
        out.append(cur)
    return out


def run_track(args):
    k, x_mm, volts, work = args
    d = Path(work) / f"trk{k}"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copytree(BUILD / "gas_file", d / "gas_file", dirs_exist_ok=True)
    deck = gas_deck() + cell_deck(volts) + signal_deck(x_mm) + "&STOP\n"
    (d / "deck.gar").write_text(deck)
    r = subprocess.run(["apptainer", "run", SIF, "garfield-9", "-batch"], input=deck, text=True,
                       capture_output=True, cwd=d)
    (d / "log.txt").write_text(r.stdout + r.stderr)
    res = {}
    for plane in LABELS:
        f = d / f"{plane}.dat"
        if not f.exists():
            raise RuntimeError(f"no {f}; see {d / 'log.txt'}")
        sig = {}
        direct = {}
        for title, wx, v in parse(f):
            v = np.array(v)
            key = round(wx - x_mm, 2)
            sig[key] = sig.get(key, 0) + v
            if "Direct" in title:
                direct[key] = float(np.abs(v).sum())
        res[plane] = (sig, direct)
    return k, x_mm, res


def sbnd_drift_field(run_name):
    """Plane-averaged drift field [V/cm] firep solves for an SBND run."""
    from firep import bias as B
    sol = B.solve(sbnd.load_config(sbnd.RUNS[run_name]))
    return {g.name: g.field for g in sol.gaps}["cathode-u"]


def cathode_for_field(e_vcm):
    """Cathode-plane voltage of Garfield's cell for drift field e_vcm."""
    from firep import bias as B
    base = sbnd.RUNS["gfgeom"]
    def field(v):
        sol = B.solve(sbnd.load_config(replace(base, cathode=v)))
        return {g.name: g.field for g in sol.gaps}["cathode-u"]
    v1, v2 = -10000.0, -5000.0
    f1, f2 = field(v1), field(v2)
    return v1 + (e_vcm - f1) * (v2 - v1) / (f2 - f1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cathode-volts", type=float)
    g.add_argument("--drift-field", type=float)
    g.add_argument("--run")
    ap.add_argument("--tracks", default=None)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--keep", default=None)
    a = ap.parse_args()
    sbnd_field = None
    if a.run is not None:
        sbnd_field = sbnd_drift_field(a.run)
        volts = -10000.0 if a.run == "nominal" else cathode_for_field(sbnd_field)
        a.drift_field = sbnd_field
    elif a.cathode_volts is not None:
        volts = a.cathode_volts
    else:
        volts = cathode_for_field(a.drift_field)
    tracks = TRACKS_MM
    if a.tracks:
        lo, hi, step = (float(x) for x in a.tracks.split(":"))
        tracks = list(np.round(np.arange(lo, hi + 0.5 * step, step), 4))
    work = a.keep or tempfile.mkdtemp(prefix="gfsbnd-", dir=str(Path.home() / "tmp"))
    tasks = [(k, x, volts, work) for k, x in enumerate(tracks)]
    with ProcessPoolExecutor(a.jobs) as ex:
        results = list(ex.map(run_track, tasks))
    planes = []
    landing = {}
    for ip, (plane, loc) in enumerate((("U", 6.0), ("V", 3.0), ("Y", 0.0))):
        paths = {}
        for k, x_mm, res in results:
            sig, direct = res[plane]
            for key, v in sig.items():
                paths[key] = v
            for key, s in direct.items():
                if s > 0:
                    landing[f"{x_mm:.3f}"] = {"U": "u", "V": "v", "Y": "w"}[plane]
        plist = [{"PathResponse": {"current": {"array": {"elements": (SCALE * paths[p]).tolist()}},
                                   "pitchpos": p, "wirepos": 0.0}} for p in sorted(paths)]
        planes.append({"PlaneResponse": {"paths": plist, "planeid": ip, "location": loc, "pitch": 3.0}})
    for k, x_mm, res in results:
        landing.setdefault(f"{x_mm:.3f}", "none")
    fr = {"FieldResponse": {"planes": planes, "axis": [1.0, 0.0, 0.0], "origin": 100.0,
                            "tstart": 0.0, "period": 100.0, "speed": 0.00159},
          "meta": {"cathode_volts": volts, "drift_field": a.drift_field, "run": a.run,
                   "cell_drift_field": None, "landing": landing,
                   "deck": "cell_sbnd_run.gar (cathode voltage replaced)"}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with bz2.open(a.out, "wt") as fp:
        json.dump(fr, fp)
    print(json.dumps(fr["meta"]))
    if not a.keep:
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
