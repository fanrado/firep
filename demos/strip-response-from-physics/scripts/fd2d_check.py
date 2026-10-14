#!/usr/bin/env python3
"""The 2D finite-difference reference and where its grid puts the edges.

    fd2d_check.py SLOTS_DRIFT.npz OUT.json [--device cuda:0]

A finite-difference copper layer is the set of nodes inside the copper, so
its edges sit up to half a spacing from the true ones, by an amount that
depends on how the grid falls on the strips.  For each spacing the FD drift
solution of the 2D slot model is computed on the grid as placed (x0 = 0) and
shifted by half a spacing, and compared with the spectral solution at the
probes of convergence.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdvd as P  # noqa: E402
import fd2d  # noqa: E402
import solve as SV  # noqa: E402
from convergence import probes2d  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drift")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    st, _ = SV.load(a.drift, a.device)
    pr = probes2d()
    vs = st.at(pr[:, 0], pr[:, 1], pr[:, 2])
    vtop = float(st.plane(40.0).mean())
    L = P.cell_vectors("slots", "drift")[0][0]
    rows = []
    for h in (0.05, 0.025, 0.0125):
        for shift in (0.0, 0.5):
            x, y, V = fd2d.solve("slots", h, 40.0, vtop, 1.0, x0=shift * h)
            fdv = []
            for px, py in pr[:, :2]:
                row = V[int(round((py - P.Y_LO) / h))]
                fdv.append(np.interp(px, x, row, period=L))
            d = np.array(fdv) - vs
            rows.append(dict(h=h, shift=shift, rms=float(np.sqrt(np.mean(d * d))), max=float(np.abs(d).max()),
                             copper_nodes=int(round(np.mean([(P.layer_sdf(p, "slots", 1.0)(x, np.ones_like(x)) < 0).sum()
                                                             for p in P.PLANES])))))
            print(json.dumps(rows[-1]), flush=True)
    Path(a.out).write_text(json.dumps(dict(rows=rows, cell=L), indent=1))


if __name__ == "__main__":
    main()
