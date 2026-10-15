#!/usr/bin/env python3
"""Electron landing for a drift solution: where electrons from the response
plane end, and how long they take.

    landing.py SOLUTION.npz OUT.npz [--n 4000] [--y0 100] [--paths 40]

SOLUTION is a drift solution from solve.py (any model).  Electrons start at
``--y0`` (mm) at random over the cell (in 2D, across it) and follow -E until
they reach copper, enter a board outside an opening, or leave the domain.
OUT holds the start points, labels and times, ``--paths`` stored paths, and a
summary (landing fractions in percent, transit-time quantiles).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdvd as P  # noqa: E402

from firep import strips as S  # noqa: E402

YS = np.unique(np.r_[np.linspace(-10, -1, 37), np.arange(-1, 18.0, 0.01), np.linspace(18, 40, 89),
                     np.linspace(40, 120, 81)])


def volume_of(path, device):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    if meta["model"] == "fr4":
        import fv
        sol = fv.FVSolution(meta["problem"], "fr4", meta["theta"], meta["Lx"], meta["Lz"], meta["hx"],
                            meta["hz"], z["y"], torch.as_tensor(z["V"], device=device, dtype=torch.float64),
                            meta["iterations"], meta["rel_residual"])
        return fv.FVVolume(sol), meta, 0.5 * meta["h"]
    import solve as SV
    st, meta = SV.load(path, device)
    ys = YS if meta["model"] != "slice" and meta["model"] != "slots" else \
        np.unique(np.r_[np.linspace(-10, -1, 37), np.arange(-1, 18.0, 0.005), np.linspace(18, 120, 205)])
    return S.Volume(st, ys), meta, 0.005


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solution")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--y0", type=float, default=100.0)
    ap.add_argument("--paths", type=int, default=40)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    vol, meta, tol = volume_of(a.solution, a.device)
    model, z0 = meta["model"], meta.get("z0", 0.0)
    e1, e2 = P.cell_vectors(model, "drift")
    rng = np.random.default_rng(a.seed)
    s = rng.uniform(size=a.n)
    t = rng.uniform(size=a.n) if model in ("nofr4", "fr4") else np.zeros(a.n)
    start = np.column_stack((s * e1[0] + t * e2[0], np.full(a.n, a.y0), s * e1[1] + t * e2[1]))
    layers = [S.Layer(p.name, p.y, P.layer_sdf(p, model, z0), None) for p in P.PLANES]
    op = P.open_sdf(model, z0)
    if hasattr(vol, "sol"):           # finite volumes: the openings as the grid has them
        import fv
        op = fv.staircase_open("fr4", z0, vol.sol.hx, vol.sol.hz, vol.sol.V.shape[1], vol.sol.V.shape[2],
                               vol.sol.theta)
    kw = dict(boards=P.BOARDS, open_sdf=op, layers=layers, y_lo=P.Y_LO, y_hi=P.Y_HI, land_tol=tol)
    res = S.trace(vol, start, **kw)
    if hasattr(vol, "sol"):
        import fv
        res.label = fv.relabel_rims(res.label, res.end, vol.sol.hx, model, z0)
    sel = np.linspace(0, a.n - 1, a.paths).astype(int)
    pr = S.trace(vol, start[sel], store_every=2, **kw)
    names, counts = np.unique(res.label, return_counts=True)
    frac = {str(k): float(100 * c / a.n) for k, c in zip(names, counts)}
    w = res.label == "w"
    q = np.quantile(res.time[w], [0.05, 0.5, 0.95]).tolist() if w.any() else []
    summary = dict(model=model, z0=z0, n=a.n, y0=a.y0, landing=frac, time_w_q=q)
    print(json.dumps(summary))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, start=start, label=res.label, time=res.time, end=res.end,
             paths=np.array(pr.paths, dtype=object), path_label=pr.label, summary=json.dumps(summary))
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
