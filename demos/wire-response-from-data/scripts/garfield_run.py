#!/usr/bin/env python3
"""Run Garfield (garfield-9, in its apptainer image) on a 2D wire cell.

    garfield_run.py OUT.npz [--vw V] [--impacts N | --impact-list mm,...]
                    [--shift w=MM,u=MM,...] [--ground MM] [--cathode Y,V]
                    [--nodiffusion] [--tarball OUT.tar.gz] [--jobs 16]

The cell is X. Ning's PDHD one (reference/wirecell-field-sim/generate_cell.sh)
written from parameters: planes G U V W at y = 14.13, 9.42, 4.71, 0 mm, pitch
4.71 mm, wire diameter 150 um, biases -665, -370, 0, V_W; a solid plane at
``--ground`` (default -4.71 mm, 0 V) and the cathode plane at 204 mm,
-10151 V.  Each plane is 101 wires (40 dummies, 21 readout, 40 dummies), so the
cell is finite, not periodic.  ``--shift`` moves a whole plane along x, which
gives a 2D phase slice.

One electron per impact starts at y = 100 mm.  The gas file (gas.gar) gives
only a drift-velocity table, no diffusion coefficients, so ``diffusion`` has
no effect and every path is a deterministic drift line.  Runs are
reproducible, but changing the deck in ways that leave the physics alone
(e.g. the order of the rows) moves individual paths by up to ~2%: that is
Garfield's numerical precision here.  Impacts are launched in separate
processes (``--jobs``).  The x = 0 impact is nudged to 1e-4 mm as in the
original scripts.

Output npz: ``current`` [3 (u, v, w), 21 wires, nimp, nt] in electrons/us of
induced charge on the wire (Garfield's direct plus cross-talk records, as
wire-cell-python sums them), ``time`` [us], ``impact`` [mm], ``wire_x`` [mm]
of the readout wires, ``cell`` (the deck), and ``params`` (json).  With
``--tarball``, the .dat files are also packed in the layout
``wirecell-sigproc convert-garfield`` reads (``<impact mm>_{U,V,Y}.dat``).
"""
import argparse
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SIF = os.environ.get("GARFIELD_SIF", str(Path.home() / "tmp/garfield-sl7.sif"))
REF = Path(__file__).resolve().parents[3] / "reference/wirecell-field-sim"
PITCH = 4.71                      # mm
E_PER_US_IN_UA = 1.602176634e-7   # one electron per us in micro-ampere
# (plane, y [mm], bias [V], readout label, dummy label), in X. Ning's deck
# order: Garfield's diffusion random walks depend on it.
PLANES = [("w", 0.0, 0.0, "d", "y"), ("v", 4.71, 0.0, "l", "v"),
          ("u", 9.42, -370.0, "s", "u"), ("g", 14.13, -665.0, "k", "g")]
OUTFILE = {"u": "U", "v": "V", "w": "Y"}


def cell_deck(vw, shift, ground, cathode, nwire=21, ndummy=40, diameter=0.15):
    """The &CELL section, in Garfield's cm."""
    cy, cv = cathode
    out = ["&CELL", 'cell-id "PDHD wires"', "",
           f"plane y={cy / 10:g} v={cv:g} label p1",
           f"plane y={ground / 10:g} v=0 label p2", "", "ROWS"]
    p = PITCH / 10
    first = -(ndummy + nwire // 2) * p
    for name, y, v, label, dummy in PLANES:
        v = vw if name == "w" else v
        dx = shift.get(name, 0.0) / 10
        x0 = first + dx
        x1 = -(nwire // 2) * p + dx
        x2 = (nwire // 2 + 1) * p + dx
        out += [f"{dummy}1 {ndummy} {diameter / 10:g} {x0:.6f}+i*{p:g} {y / 10:g} {v:g}",
                f"{label} {nwire} {diameter / 10:g} {x1:.6f}+i*{p:g} {y / 10:g} {v:g}",
                f"{dummy}2 {ndummy} {diameter / 10:g} {x2:.6f}+i*{p:g} {y / 10:g} {v:g}"]
    return "\n".join(out) + "\n\n"        # a blank line ends the ROWS block


def signal_deck(x_mm, ystart, diffusion, files):
    """The &SIGNAL and &DRIFT sections for one electron at x_mm."""
    xc = x_mm / 10
    dif = "diffusion" if diffusion else "nodiffusion"
    sig = f"signal noavalanche {dif} noatta noion-tail electron-pulse new"
    out = ["&SIGNAL", "opt nocluster-print nocluster-plot", "avalanche fixed 1",
           "int-par int-acc 1e-9 max-step 0.1", "area -3. -.2 3. 10.2",
           f"track {xc:.6f} {ystart / 10:g} {xc:.6f} {ystart / 10:g} fixed-number lines 1",
           "window 0. 0.1 1000"]
    for label, f in files:
        out += [f"select {label}", sig, f'write-signal dataset "{f}" format spice']
    out += ["&stop"]
    return "\n".join(out) + "\n"


def parse_dat(text):
    """{wire number: (x_mm, t_us array, current_uA array)} with records summed."""
    recs = {}
    for rec in text.split("\n% ")[0:]:
        lines = rec.split("\n")
        hdr = next((i for i, l in enumerate(lines) if l.strip().startswith("Wire ")), None)
        if hdr is None:
            continue
        w = lines[hdr].split()
        num = int(w[1])
        x = float(w[6].split("=")[1][1:-1].split(",")[0]) * 10.0
        vals = []
        for l in lines:
            l = l.strip()
            if l.startswith("+") and not l.startswith("+ TIME") and not l.startswith("+ VALUE"):
                l = l.lstrip("+").replace("(", " ").replace(")", " ")
                vals += [float(s) for s in l.split()]
        a = np.array(vals).reshape(-1, 2)
        if num in recs:
            recs[num] = (x, a[:, 0], recs[num][2] + a[:, 1])
        else:
            recs[num] = (x, a[:, 0], a[:, 1])
    return recs


def run_one(k, x_mm, cell, ystart, diffusion, work, keep):
    d = Path(work) / f"imp{k:04d}"
    d.mkdir(parents=True, exist_ok=True)
    files = [(lab, str(d / f"{pl}.dat")) for pl, _, _, lab, _ in PLANES if pl != "g"]
    deck = (Path(REF / "gas.gar").read_text().replace("./gas_file/", str(REF / "gas_file") + "/")
            + cell + signal_deck(x_mm, ystart, diffusion, files) + "&stop\n")
    (d / "track.gar").write_text(deck)
    r = subprocess.run(["apptainer", "run", SIF, "garfield-9", "-batch"],
                       input=deck, text=True, capture_output=True, cwd=d)
    (d / "log.txt").write_text(r.stdout + r.stderr)
    out = {}
    for pl in "uvw":
        f = d / f"{pl}.dat"
        if not f.exists():
            raise RuntimeError(f"garfield wrote no {f}; see {d / 'log.txt'}")
        out[pl] = parse_dat(f.read_text())
    if not keep:
        shutil.rmtree(d)
    return out


def run_table(impacts, vw=0.0, shift=None, ground=-4.71, cathode=(204.0, -10151.0),
              ystart=100.0, diffusion=True, jobs=16, work=None, keep=False):
    """Run one electron per impact [mm, relative to the central W wire]; return
    the table dict (see module doc).  ``keep`` leaves the .dat files in ``work``."""
    imp = np.asarray(impacts, dtype=float)
    launch = np.where(imp == 0.0, 1e-4, imp)
    shift = dict(shift or {})
    cell = cell_deck(vw, shift, ground, cathode)
    own = work is None
    work = work or tempfile.mkdtemp(prefix="garfield-", dir=os.environ.get("GARFIELD_TMP"))
    n = len(launch)
    with ProcessPoolExecutor(jobs) as ex:          # parsing the .dat text is GIL-bound
        res = list(ex.map(run_one, range(n), launch, [cell] * n, [ystart] * n,
                          [diffusion] * n, [work] * n, [keep] * n))
    if own and not keep:
        shutil.rmtree(work, ignore_errors=True)
    wires = sorted(res[0]["w"])
    t = res[0]["w"][wires[0]][1]
    cur = np.zeros((3, len(wires), len(imp), len(t)))
    wire_x = np.zeros((3, len(wires)))
    for j, pl in enumerate("uvw"):
        ws = sorted(res[0][pl])
        for i, r in enumerate(res):
            for iw, num in enumerate(ws):
                x, tt, c = r[pl][num]
                cur[j, iw, i] = c / E_PER_US_IN_UA
                wire_x[j, iw] = x
    params = dict(vw=vw, shift=shift, ground=ground, cathode=list(cathode), ystart=ystart,
                  diffusion=diffusion, pitch=PITCH, sif=SIF)
    return dict(current=cur, time=t, impact=imp, wire_x=wire_x, cell=cell,
                params=json.dumps(params), work=work)


def save(path, table):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: v for k, v in table.items() if k != "work"})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--vw", type=float, default=0.0)
    ap.add_argument("--impacts", type=int, default=6, help="uniform 0..p/2, inclusive")
    ap.add_argument("--impact-list", default=None, help="comma separated, mm")
    ap.add_argument("--impact-step", type=float, default=None,
                    help="uniform 0..p/2 with this step [mm], instead of --impacts")
    ap.add_argument("--shift", default="", help="e.g. u=2.355,w=1.0 (mm)")
    ap.add_argument("--ground", type=float, default=-4.71, help="ground plane y [mm]")
    ap.add_argument("--cathode", default="204,-10151", help="y [mm], V")
    ap.add_argument("--ystart", type=float, default=100.0)
    ap.add_argument("--nodiffusion", action="store_true")
    ap.add_argument("--tarball", default=None)
    ap.add_argument("--keep", default=None, help="keep the work directory here")
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()

    if a.impact_list:
        imp = np.array([float(s) for s in a.impact_list.split(",")])
    elif a.impact_step:
        n = int(round(PITCH / 2 / a.impact_step))
        imp = np.round(np.arange(n + 1) * a.impact_step, 6)
    else:
        imp = np.linspace(0.0, PITCH / 2, a.impacts)
    shift = {k: float(v) for k, v in (s.split("=") for s in a.shift.split(",") if s)}
    cathode = tuple(float(s) for s in a.cathode.split(","))
    keep = bool(a.keep or a.tarball)
    work = a.keep or (tempfile.mkdtemp(prefix="garfield-") if a.tarball else None)
    tab = run_table(imp, a.vw, shift, a.ground, cathode, a.ystart, not a.nodiffusion,
                    a.jobs, work, keep)
    save(a.out, tab)
    if a.tarball:
        with tarfile.open(a.tarball, "w:gz") as tf:
            for k, x in enumerate(imp):
                tag = "0.0" if x == 0 else f"{x:.3f}"
                for pl in "uvw":
                    tf.add(Path(work) / f"imp{k:04d}" / f"{pl}.dat",
                           arcname=f"garfield/{tag}_{OUTFILE[pl]}.dat")
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    cur, t = tab["current"], tab["time"]
    q = cur.sum(axis=-1) * (t[1] - t[0])
    print(f"{a.out}: {len(imp)} impacts; central-wire net charge [e] by impact:")
    for j, pl in enumerate("UVW"):
        print(f"  {pl}: " + " ".join(f"{v:+.3f}" for v in q[j, cur.shape[1] // 2]))


if __name__ == "__main__":
    main()
