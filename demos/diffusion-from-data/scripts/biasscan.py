#!/usr/bin/env python3
"""Transparency against the induction-plane biases at one cathode voltage.

    biasscan.py OUT.json --line v|uv [--steps 0 -5 ...] [--run nominal]
                         [--n 20000] [--nslices 32] [--device cuda]

Along a line in (U, V) bias space, starting from the run's biases:

v     V moved by each step, U and W fixed.
uv    U and V moved together by each step, W fixed.

For each point: the plane-averaged gap fields and Bunemann ratios (firep
bias) and the fractions of electrons from the response plane that end on
U, V, W and the mesh in full 3D, phase slices and aligned 2D, traced as in
landing.py (drift solve and tracing only).
"""
import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbnd  # noqa: E402
from fig_meshgap import fields  # noqa: E402
from landing import trace, fractions  # noqa: E402


def landing(run, n, nslices, device, seed=0):
    """Landing fractions of every geometry model, as landing.py."""
    from firep import crossed as X
    rng = np.random.default_rng(seed)
    p, P, y0 = sbnd.PITCH, sbnd.PERIOD, sbnd.RESPONSE_PLANE
    out = {}
    planes, faces = sbnd.planes_and_faces(run)
    st = np.column_stack((rng.uniform(-0.5, 0.5, n) * p, np.full(n, y0), rng.uniform(0, P, n)))
    out["full3d"] = fractions(trace(planes, faces, st, device, run.temperature))
    labs, m = [], n // nslices
    for j in range(nslices):
        z = (j + rng.uniform()) / nslices * P
        off = X.slice_offsets(planes, "w", 0, z)
        sl = X.aligned(planes, {k: float(v) for k, v in off.items()})
        st = np.column_stack((rng.uniform(-0.5, 0.5, m) * p, np.full(m, y0), np.zeros(m)))
        labs.append(trace(sl, faces, st, device, run.temperature))
    out["slices"] = fractions(np.concatenate(labs))
    planes, faces = sbnd.planes_and_faces(replace(run, delta=0.0), angles={k: 0.0 for k in sbnd.PLANES})
    st = np.column_stack((rng.uniform(-0.5, 0.5, n) * p, np.full(n, y0), np.zeros(n)))
    out["aligned"] = fractions(trace(planes, faces, st, device, run.temperature))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--line", choices=["v", "uv"], required=True)
    ap.add_argument("--steps", type=float, nargs="+", default=None)
    ap.add_argument("--run", default="nominal")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--nslices", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    base = sbnd.run_from_spec(a.run)
    steps = a.steps if a.steps is not None else list(np.arange(0.0, -40.1 if a.line == "v" else -60.1, -5.0))
    need = (1 + 2 * math.pi * sbnd.RADIUS / sbnd.PITCH) / (1 - 2 * math.pi * sbnd.RADIUS / sbnd.PITCH)
    rows = []
    for s in steps:
        bias = dict(base.bias)
        bias["v"] += s
        if a.line == "uv":
            bias["u"] += s
        run = replace(base, bias=bias)
        ed, euv, evw, ewm = fields(run)
        rows.append(dict(step=float(s), bias=bias, ed=ed, euv=euv, evw=evw, ewm=ewm,
                         ru=euv / ed, rv=evw / euv,
                         models=landing(run, a.n, a.nslices, a.device)))
        print(json.dumps(rows[-1]), flush=True)
    res = dict(run=base.name, cathode=base.cathode, mesh_gap=base.mesh_gap, line=a.line,
               n=a.n, need=need, rows=rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
