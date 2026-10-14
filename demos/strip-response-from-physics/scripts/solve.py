#!/usr/bin/env python3
"""Solve one model and problem of the PDVD anode and save the solution.

    solve.py MODEL PROBLEM OUT.npz [--h H] [--H HC] [--iters N] [--z0 Z]
             [--n-strips N] [--device cuda:0]

MODEL: slots | slice (2D), nofr4 (3D, uniform permittivity): spectral single
layers fitted by least squares (firep.strips); fr4 (3D with the FR4 boards):
finite volumes (fv.py).  PROBLEM: drift | u | v | w (weighting).

For the spectral models OUT holds the coarse density fields (enough to rebuild
the solution with pdvd.build) and these error measures of the potential on
the copper, in volts (drift) or in units of the sensing strip's potential:

* ``node``: RMS and max over every copper node of the fine grid (the fit's
  rows);
* ``interior``: RMS over copper nodes more than two grid spacings from an
  edge or hole rim;
* ``offgrid``: RMS and max at random points on the copper between the grid
  nodes, evaluated by direct mode sums (an independent sample); and the same
  over the points more than two grid spacings from an edge
  (``offgrid_interior``).

For fr4, OUT holds the finite-volume potential and the solver's residual.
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

DEFAULT = {  # (h, H) per model family
    "2d": (0.0025, 0.025),
    "3d": (0.025, 0.05),
    "fr4": (0.05, None),
}


def errors(st, n_off: int = 4000, seed: int = 7):
    """The error measures of the module docstring, per layer and overall."""
    res = st.residuals()
    out = {}
    allv, alli = [], []
    for sh, L, r in zip(st.sheets, st.layers, res):
        m = sh.rows
        e = r[m].abs().double()
        sd = torch.as_tensor(L.sdf(st.x, st.z), device=st.dev)
        interior = (sd[m] < -2 * st.h)
        out[L.name] = dict(node_rms=float(e.pow(2).mean().sqrt()), node_max=float(e.max()),
                           interior_rms=float(e[interior].pow(2).mean().sqrt()) if interior.any() else 0.0)
        allv.append(e), alli.append(e[interior])
    a, b = torch.cat(allv), torch.cat(alli)
    out["all"] = dict(node_rms=float(a.pow(2).mean().sqrt()), node_max=float(a.max()),
                      interior_rms=float(b.pow(2).mean().sqrt()))
    # off-grid points on the copper of each layer
    rng = np.random.default_rng(seed)
    E = st.cell.E
    offs = []
    for L in st.layers:
        pts = []
        while sum(len(p) for p in pts) < n_off:
            s, t = rng.uniform(size=(2, 4 * n_off))
            if st.cell.n2 == 1:
                t = np.zeros_like(t)
            x, z = s * E[0, 0] + t * E[1, 0], s * E[0, 1] + t * E[1, 1]
            ok = L.sdf(x, z) < 0
            pts.append(np.column_stack((x[ok], z[ok])))
        pts = np.vstack(pts)[:n_off]
        v = st.at(pts[:, 0], np.full(len(pts), L.y), pts[:, 1])
        e = v - L.voltage(pts[:, 0], pts[:, 1])
        far = L.sdf(pts[:, 0], pts[:, 1]) < -2 * st.h
        out[L.name].update(offgrid_rms=float(np.sqrt(np.mean(e * e))), offgrid_max=float(np.abs(e).max()),
                           offgrid_interior_rms=float(np.sqrt(np.mean(e[far] ** 2))),
                           offgrid_interior_max=float(np.abs(e[far]).max()))
        offs.append((e, far))
    o = np.concatenate([e for e, _ in offs])
    oi = np.concatenate([e[f] for e, f in offs])
    out["all"].update(offgrid_rms=float(np.sqrt(np.mean(o * o))), offgrid_max=float(np.abs(o).max()),
                      offgrid_interior_rms=float(np.sqrt(np.mean(oi * oi))),
                      offgrid_interior_max=float(np.abs(oi).max()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(P.MODELS))
    ap.add_argument("problem", choices=["drift", "u", "v", "w"])
    ap.add_argument("out")
    ap.add_argument("--h", type=float, default=None)
    ap.add_argument("--H", type=float, default=None)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--z0", type=float, default=0.0)
    ap.add_argument("--n-strips", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-offgrid", action="store_true")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(model=a.model, problem=a.problem, z0=a.z0,
                n_strips=a.n_strips if a.n_strips else P.N_WEIGHT.get(a.problem))
    if a.model == "fr4":
        import fv
        h = a.h or DEFAULT["fr4"][0]
        t0 = time.time()
        # weighting cells are large (up to ~1e8 nodes): single precision there
        big = a.problem != "drift"
        sol = fv.solve(a.problem, "fr4", h, a.n_strips, device=a.device, log=print,
                       dtype=torch.float32 if big else torch.float64, tol=1e-6 if big else 1e-8)
        meta.update(h=h, iterations=sol.iterations, rel_residual=sol.rel_residual, wall_s=time.time() - t0,
                    precision="float32" if big else "float64",
                    theta=sol.theta, Lx=sol.Lx, Lz=sol.Lz, hx=sol.hx, hz=sol.hz)
        print(json.dumps(meta))
        np.savez_compressed(out, V=sol.V.float().cpu().numpy(), y=sol.y, meta=json.dumps(meta))
        out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
        return
    fam = "2d" if a.model in ("slots", "slice") else "3d"
    h = a.h or DEFAULT[fam][0]
    H = a.H or DEFAULT[fam][1]
    t0 = time.time()
    st = P.build(a.model, a.problem, h, H, a.n_strips, z0=a.z0, device=a.device)
    t_build = time.time() - t0
    t0 = time.time()
    fit = st.fit(iters=a.iters, tol=1e-12, log=print, log_every=max(a.iters // 10, 1))
    t_fit = time.time() - t0
    meta.update(h=h, H=H, grid=[st.cell.n1, st.cell.n2], coarse=[st.c1, st.c2],
                unknowns=int(sum(int(m.sum()) for m in st.umask)),
                iterations=fit.iterations, fit_s=t_fit, build_s=t_build,
                charges=st.charges(), history=fit.history)
    if not a.no_offgrid:
        meta["errors"] = errors(st)
    else:
        meta["errors"] = {}
    print(json.dumps({k: v for k, v in meta.items() if k != "history"}, indent=1))
    np.savez_compressed(out, **{f"u{i}": u.cpu().numpy() for i, u in enumerate(st.u)}, meta=json.dumps(meta))
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))


def load(path, device="cuda:0"):
    """Rebuild a saved spectral solution: ``(stack, meta)``."""
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    st = P.build(meta["model"], meta["problem"], meta["h"], meta["H"], meta.get("n_strips"),
                 z0=meta.get("z0", 0.0), device=device)
    st.u = [torch.as_tensor(z[f"u{i}"], device=st.dev, dtype=st.dt) for i in range(len(st.sheets))]
    st._spec = None
    return st, meta


if __name__ == "__main__":
    main()
