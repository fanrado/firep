#!/usr/bin/env python3
"""Where electrons from the response plane end: fractions on U, V, W and the
mesh, for one SBND run and every geometry model.

    landing.py OUT.json --run NAME [--n 4000] [--nslices 32] [--device cuda]
                        [--garfield-volts V]

Electrons start 100 mm above W at random positions over one W pitch (and,
for full 3D, over one U/V crossing period along the wire) and are traced
through the solved drift field (firep.wires3d, analytic basis) until they
land.  Models:

aligned   U, V, W parallel and stacked.
slices    ``--nslices`` phase slices across W, n / nslices electrons each.
full3d    U and V at -+60 deg with SBND's lattice registration.
gfcell    Garfield's cell (aligned, ground plane 20 mm below W, cathode
          plane 204 mm above W at ``--garfield-volts``), traced by firep.

Labels: u, v, w (wires), mesh (reached the plane below W), cathode,
stalled.
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbnd  # noqa: E402

LABELS = ["u", "v", "w", "mesh", "cathode", "stalled"]


def trace(planes, faces, starts, device, temperature):
    import torch
    from firep import wires3d as W
    torch.set_default_dtype(torch.float64)
    dm = W.Wires3D.for_problem(planes, faces, W.Problem("drift"), 2.2, 3, device=device)
    dm.fit(n_per=max(3000, dm.ncols), region=dict(angle=0.0, u=(-30, 30), v=(-30, 30)))
    land = W.drift(dm, starts, temperature=temperature)
    return np.array(land.label)


def fractions(labels):
    return {k: float(np.mean(labels == k)) for k in LABELS}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--nslices", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--garfield-volts", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from firep import crossed as X
    run = sbnd.RUNS[a.run]
    rng = np.random.default_rng(a.seed)
    p, P, y0 = sbnd.PITCH, sbnd.PERIOD, sbnd.RESPONSE_PLANE
    res = dict(run=a.run, n=a.n, cathode=run.cathode, models={})

    # aligned 2D
    planes, faces = sbnd.planes_and_faces(replace(run, delta=0.0), angles={k: 0.0 for k in sbnd.PLANES})
    st = np.column_stack((rng.uniform(-0.5, 0.5, a.n) * p, np.full(a.n, y0), np.zeros(a.n)))
    res["models"]["aligned"] = fractions(trace(planes, faces, st, a.device, run.temperature))
    # full 3D
    planes, faces = sbnd.planes_and_faces(run)
    st = np.column_stack((rng.uniform(-0.5, 0.5, a.n) * p, np.full(a.n, y0), rng.uniform(0, P, a.n)))
    res["models"]["full3d"] = fractions(trace(planes, faces, st, a.device, run.temperature))
    # phase slices
    labs = []
    m = a.n // a.nslices
    for j in range(a.nslices):
        z = (j + rng.uniform()) / a.nslices * P
        off = X.slice_offsets(planes, "w", 0, z)
        sl = X.aligned(planes, {k: float(v) for k, v in off.items()})
        st = np.column_stack((rng.uniform(-0.5, 0.5, m) * p, np.full(m, y0), np.zeros(m)))
        labs.append(trace(sl, faces, st, a.device, run.temperature))
    res["models"]["slices"] = fractions(np.concatenate(labs))
    # Garfield's cell, traced by firep
    if a.garfield_volts is not None:
        gf = replace(sbnd.RUNS["gfgeom"], cathode=a.garfield_volts)
        planes, faces = sbnd.planes_and_faces(gf, angles={k: 0.0 for k in sbnd.PLANES})
        st = np.column_stack((rng.uniform(-0.5, 0.5, a.n) * p, np.full(a.n, y0), np.zeros(a.n)))
        res["models"]["gfcell"] = fractions(trace(planes, faces, st, a.device, run.temperature))
        res["garfield_volts"] = a.garfield_volts
    print(json.dumps(res, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
