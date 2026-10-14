#!/usr/bin/env python3
"""Finite-difference reference for the 2D strip models (uniform permittivity).

    fd2d.py MODEL OUT.npz [--h 0.025] [--ytop 40] [--z0 Z]

A five-point Laplacian on a uniform grid, periodic in x over the drift cell
(15.3 mm), from the grounded face at y = -10 mm to ``--ytop``.  Copper nodes
(zero-thickness layers on grid rows) are Dirichlet at their potential; the top
row is Dirichlet at the cathode-side value, which must be uniform there (the
spectral solution's ripple at 40 mm is below 1e-10 V).  The top value is taken
from a spectral solve.  Solved by a sparse direct factorisation.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdvd as P  # noqa: E402


def solve(model, h, ytop, vtop, z0=1.0, x0=0.0):
    """``x0`` shifts the grid in x, which moves the copper edges relative to
    the nodes."""
    e1, _ = P.cell_vectors(model, "drift")
    nx = int(round(e1[0] / h))
    ny = int(round((ytop - P.Y_LO) / h)) + 1
    x = x0 + np.arange(nx) * h
    y = P.Y_LO + np.arange(ny) * h
    fixed = np.zeros((ny, nx), bool)
    val = np.zeros((ny, nx))
    fixed[0], val[0] = True, 0.0
    fixed[-1], val[-1] = True, vtop
    for p in P.PLANES:
        j = int(round((p.y - P.Y_LO) / h))
        assert abs(y[j] - p.y) < 1e-9, "layer not on a grid row"
        cu = P.layer_sdf(p, model, z0)(x, np.full_like(x, z0)) < 0
        fixed[j, cu] = True
        val[j, cu] = p.potential
    idx = -np.ones((ny, nx), int)
    free = ~fixed
    idx[free] = np.arange(free.sum())
    rows, cols, data = [], [], []
    b = np.zeros(free.sum())
    J, I = np.nonzero(free)
    me = idx[J, I]
    rows.append(me), cols.append(me), data.append(np.full(len(me), -4.0))
    for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        jj, ii = J + dj, (I + di) % nx
        nb = idx[jj, ii]
        isfree = nb >= 0
        rows.append(me[isfree]), cols.append(nb[isfree]), data.append(np.ones(isfree.sum()))
        np.add.at(b, me[~isfree], -val[jj[~isfree], ii[~isfree]])
    A = sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(len(b), len(b)))
    sol = spla.spsolve(A.tocsc(), b)
    V = val.copy()
    V[free] = sol
    return x, y, V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--h", type=float, default=0.025)
    ap.add_argument("--ytop", type=float, default=40.0)
    ap.add_argument("--vtop", type=float, required=True)
    ap.add_argument("--z0", type=float, default=1.0)
    a = ap.parse_args()
    x, y, V = solve(a.model, a.h, a.ytop, a.vtop, a.z0)
    np.savez(a.out, x=x, y=y, V=V, h=a.h)


if __name__ == "__main__":
    main()
