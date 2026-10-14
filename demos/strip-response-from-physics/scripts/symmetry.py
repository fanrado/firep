#!/usr/bin/env python3
"""Dependence of a weighting solution on the size of its periodic cell.

    symmetry.py DRIFT_SLOTS.npz OUT.npz [--wires 21,42,84,168] [--wires3d 21,42]
                [--device cuda:0]

2D slot model, W sensing: cells of N strips (images of the sensing strip
every N pitches).  For each N: the weighting potential across the plane at
several heights, and the induced charge on strips 0..10 along electron paths
from y = 100 mm (traced in the slot model's drift field, impacts across half a
pitch).  In 3D (uniform model) the potential above the anode for two cell
sizes, averaged along W.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdvd as P  # noqa: E402
import solve as SV  # noqa: E402
from firep import strips as S  # noqa: E402

KMAX = 10
HEIGHTS = (1.0, 5.0, 10.0, 20.0, 50.0, 100.0)
TICK = 0.1


def window(st, ys, half):
    """Weighting potential on planes ``ys`` over |x| <= half (x = 0 the
    sensing strip), on the fine grid: (len(ys), nx) and the x values."""
    x = st.x[:, 0]
    xs = np.where(x > st.cell.E[0, 0] / 2, x - st.cell.E[0, 0], x)
    sel = np.flatnonzero(np.abs(xs) <= half)
    order = np.argsort(xs[sel])
    sel = sel[order]
    selt = torch.as_tensor(sel, device=st.dev)
    out = torch.stack([st.plane(float(y))[selt, 0] for y in ys])
    return out.cpu().numpy(), xs[sel]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drift")
    ap.add_argument("out")
    ap.add_argument("--wires", default="21,42,84,168")
    ap.add_argument("--wires3d", default="21,42")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    pw = P.plane("w").pitch
    h, H = 0.0025, 0.025
    Ns = [int(s) for s in a.wires.split(",")]
    # drift paths in the slot model
    dst, _ = SV.load(a.drift, a.device)
    ysv = np.unique(np.r_[np.linspace(-10, -1, 37), np.arange(-1, 18.0, 0.005), np.linspace(18, 120, 205)])
    vol = S.Volume(dst, ysv)
    imp = np.linspace(0, 0.5 * pw, 21)
    start = np.column_stack((imp, np.full(len(imp), 100.0), np.zeros(len(imp))))
    layers = [S.Layer(p.name, p.y, P.layer_sdf(p, "slots"), None) for p in P.PLANES]
    tr = S.trace(vol, start, boards=P.BOARDS, open_sdf=P.open_sdf("slots"), layers=layers,
                 y_lo=P.Y_LO, y_hi=P.Y_HI, store_every=1, land_tol=0.005, step_max=0.1)
    paths = tr.paths
    tmax = max(p[-1, 3] for p in paths)
    grid_t = np.arange(0, tmax + 2, TICK)
    # weighting potential tables for each N on a y grid, |x| <= (KMAX + 1.5) pitches
    yt = np.unique(np.r_[np.linspace(-10, -0.5, 20), np.arange(-0.5, 17.5, 0.01), np.linspace(17.5, 101, 168)])
    out = dict(heights=np.array(HEIGHTS), impacts=imp, time=grid_t[:-1] + TICK / 2)
    summary = {}
    for N in Ns:
        st = P.build("slots", "w", h, H, N, device=a.device)
        f = st.fit(iters=a.iters, tol=1e-12)
        prof, xs = window(st, HEIGHTS, (KMAX + 0.5) * pw)
        tab, xt = window(st, yt, (KMAX + 1.5) * pw)
        out[f"prof{N}"], out[f"x{N}"] = prof, xs
        # induced charge Q_k(t) = phi(x - k p, y) - phi(start) along each path
        Q = np.zeros((2 * KMAX + 1, len(imp), len(grid_t)))
        for ii, p in enumerate(paths):
            for kk, k in enumerate(range(-KMAX, KMAX + 1)):
                xx = p[:, 0] - k * pw
                # bilinear on (yt, xt)
                jy = np.clip(np.searchsorted(yt, p[:, 1]) - 1, 0, len(yt) - 2)
                gy = (p[:, 1] - yt[jy]) / (yt[jy + 1] - yt[jy])
                jx = np.clip(np.searchsorted(xt, xx) - 1, 0, len(xt) - 2)
                gx = (xx - xt[jx]) / (xt[jx + 1] - xt[jx])
                v = ((1 - gy) * ((1 - gx) * tab[jy, jx] + gx * tab[jy, jx + 1])
                     + gy * ((1 - gx) * tab[jy + 1, jx] + gx * tab[jy + 1, jx + 1]))
                Q[kk, ii] = np.interp(grid_t, p[:, 3], v - v[0], right=v[-1] - v[0])
        out[f"Q{N}"] = Q
        summary[N] = dict(node_rms=f.residual_rms, iterations=f.iterations, cols=int(sum(int(m.sum()) for m in st.umask)))
        print(json.dumps({"N": N, **summary[N]}), flush=True)
        del st
        torch.cuda.empty_cache()
    # 3D uniform model, W sensing, two cell sizes: potential above the anode
    for N in (int(s) for s in a.wires3d.split(",")):
        st = P.build("nofr4", "w", 0.05, 0.1, N, device=a.device)
        f = st.fit(iters=a.iters, tol=1e-12)
        prof = []
        for y in HEIGHTS:
            V = st.plane(float(y))                # (n1 across, n2 along)
            prof.append(V.mean(1).cpu().numpy())  # averaged along W
        x = st.x[:, 0]
        xs3 = np.where(x > st.cell.E[0, 0] / 2, x - st.cell.E[0, 0], x)
        order = np.argsort(xs3)
        sel = order[np.abs(xs3[order]) <= (KMAX + 0.5) * pw]
        out[f"prof3d{N}"] = np.array(prof)[:, sel]
        out["x3d"] = xs3[sel]
        summary[f"3d{N}"] = dict(node_rms=f.residual_rms, iterations=f.iterations)
        print(json.dumps({"N3d": N, **summary[f"3d{N}"]}), flush=True)
        del st
        torch.cuda.empty_cache()
    out["summary"] = json.dumps(summary)
    np.savez(a.out, **out)


if __name__ == "__main__":
    main()
