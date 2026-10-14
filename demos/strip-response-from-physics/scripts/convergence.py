#!/usr/bin/env python3
"""Convergence and validation of the spectral strip solutions.

    convergence.py OUT.json [--device cuda:0]

1. 2D slot model, drift: fine grid h from 0.01 to 0.00125 mm (coarse spacing
   H = 10 h): copper error at nodes and probe potentials between the layers.
2. 3D uniform model, drift: h = 0.1, 0.05, 0.025 mm (H = 2 h).
3. Against independent finite differences: the 2D slot model (fd2d.py, grid
   0.05 to 0.0125 mm) and the 3D uniform model (fv.py with liquid argon
   throughout, 0.1 and 0.05 mm), at probe points more than 0.2 mm from any
   copper; for 3D also the FR4 boards with filled holes (exact for the layered
   basis) against fv.py "fr4solid".
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdvd as P  # noqa: E402
import fd2d  # noqa: E402
import fv  # noqa: E402
from firep import strips as S  # noqa: E402


def probes2d(n=60):
    x = np.linspace(0, 6 * P.D, n, endpoint=False) + 0.1275
    out = []
    for y in (-3.0, 1.6, 8.2, 14.8, 20.0, 30.0):
        out.append(np.column_stack((x, np.full(n, y), np.zeros(n))))
    return np.vstack(out)


def probes3d(n, rng, model="nofr4"):
    regions = {"below W": (-6, -0.5), "board 2 holes": (0.4, 2.8), "between boards": (4.0, 12.4),
               "board 1 holes": (13.6, 16.0), "above shield": (17.5, 28.0)}
    out = {}
    for k, (y0, y1) in regions.items():
        pts = []
        while sum(len(p) for p in pts) < n:
            x = rng.uniform(0, 6 * P.D, 4 * n); z = rng.uniform(0, 3 * P.A, 4 * n); y = rng.uniform(y0, y1, 4 * n)
            ok = np.ones(len(x), bool)
            if "holes" in k:
                ok &= P.hole_distance(x, z) < P.R_HOLE - 0.2
            for p in P.PLANES:
                ok &= np.hypot(y - p.y, np.maximum(P.sdf_full(p)(x, z), 0)) > 0.2
            pts.append(np.column_stack((x[ok], y[ok], z[ok])))
        out[k] = np.vstack(pts)[:n]
    return out


def fv_at(sol, pts):
    vol = fv.FVVolume(sol, dtype=torch.float64)
    return vol.potential(torch.as_tensor(pts, device=sol.V.device, dtype=torch.float64)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    res = {"2d": [], "3d": [], "fd2d": [], "fv3d": [], "fv3d_solid": []}
    log = lambda x: print(json.dumps(x), flush=True)  # noqa: E731

    # 1. 2D slots
    pr = probes2d()
    ref = None
    for h in (0.01, 0.005, 0.0025, 0.00125):
        t = time.time()
        st = P.build("slots", "drift", h, 10 * h, device=a.device)
        f = st.fit(iters=20000, tol=1e-13)
        v = st.at(pr[:, 0], pr[:, 1], pr[:, 2])
        res["2d"].append(dict(h=h, H=10 * h, node_rms=f.residual_rms, iterations=f.iterations,
                              probes=v.tolist(), wall=time.time() - t))
        log({"2d": h, "rms": f.residual_rms})
    best2d = st
    vtop2d = float(st.plane(40.0).mean())
    # 3. FD 2D against the finest
    vs = best2d.at(pr[:, 0], pr[:, 1], pr[:, 2])
    for hf in (0.05, 0.025, 0.0125):
        x, y, V = fd2d.solve("slots", hf, 40.0, vtop2d, 1.0)
        fdv = np.array([np.interp(px, np.r_[x, x[-1] + hf], np.r_[V[int(round((py - P.Y_LO) / hf))],
                                                                   V[int(round((py - P.Y_LO) / hf)), 0]])
                        for px, py in pr[:, :2]])
        d = fdv - vs
        res["fd2d"].append(dict(h=hf, rms=float(np.sqrt(np.mean(d * d))), max=float(np.abs(d).max())))
        log({"fd2d": hf, "rms": res["fd2d"][-1]["rms"]})

    # 2. 3D uniform
    rng = np.random.default_rng(3)
    p3 = probes3d(300, rng)
    allp = np.vstack(list(p3.values()))
    for h in (0.1, 0.05, 0.025):
        t = time.time()
        st = P.build("nofr4", "drift", h, 2 * h, device=a.device)
        f = st.fit(iters=6000, tol=1e-12)
        v = st.at(allp[:, 0], allp[:, 1], allp[:, 2])
        res["3d"].append(dict(h=h, H=2 * h, node_rms=f.residual_rms, iterations=f.iterations,
                              probes=v.tolist(), wall=time.time() - t))
        log({"3d": h, "rms": f.residual_rms})
    best3d = st
    v3 = best3d.at(allp[:, 0], allp[:, 1], allp[:, 2])
    # 3. FV 3D (liquid argon) on the whole height: same faces as the spectral solution
    for h in (0.1, 0.05):
        sol = fv.solve("drift", "lar", h, device=a.device)
        d = fv_at(sol, allp) - v3
        out = {"h": h}
        i = 0
        for k, p in p3.items():
            dd = d[i:i + len(p)]
            out[k] = dict(rms=float(np.sqrt(np.mean(dd * dd))), max=float(np.abs(dd).max()), mean=float(dd.mean()))
            i += len(p)
        res["fv3d"].append(out)
        log({"fv3d": h, **{k: v["rms"] for k, v in out.items() if k != "h"}})
        del sol
        torch.cuda.empty_cache()
    # FR4 with filled holes: the layered basis alone is exact for it
    solid = P.build("fr4", "drift", 0.025, 0.05, device=a.device)
    solid = S.SheetStack(solid.cell, solid.layers, solid.green, solid.v_lo, solid.v_hi, (solid.c1, solid.c2),
                         device=a.device)
    f = solid.fit(iters=6000, tol=1e-12)
    vs3 = solid.at(allp[:, 0], allp[:, 1], allp[:, 2])
    for h in (0.1, 0.05):
        sol = fv.solve("drift", "fr4solid", h, device=a.device)
        d = fv_at(sol, allp) - vs3
        out = {"h": h}
        i = 0
        for k, p in p3.items():
            dd = d[i:i + len(p)]
            out[k] = dict(rms=float(np.sqrt(np.mean(dd * dd))), max=float(np.abs(dd).max()), mean=float(dd.mean()))
            i += len(p)
        res["fv3d_solid"].append(out)
        log({"fv3d_solid": h, **{k: v["rms"] for k, v in out.items() if k != "h"}})
        del sol
        torch.cuda.empty_cache()
    res["probe_regions"] = list(p3)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
