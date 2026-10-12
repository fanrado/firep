#!/usr/bin/env python3
"""Parameterised potentials: the floating W plane of the bad APA.

    param.py CONFIG FIGDIR [--threads 8] [--n 400]

Aligned 2D cell, analytic basis B_c alone.  Three things are measured:

1. Linearity in the electrode potentials.  The least-squares fit is solved
   once with one right-hand side per unit problem (each plane at 1 V, every
   other conductor and face at 0; and the faces with the wires at 0), and
   the solution for any V_W is their sum.  It is compared with a direct fit
   at each V_W of a scan.
2. The W line charge c_W(V_W) (the monopole coefficient, lambda/2 pi eps0 in
   volts), exactly linear, and the potential at which it vanishes.
3. The fraction of electrons from y = 100 mm landing on W, V and the mesh
   against V_W, by tracing; and the floating equilibrium (no electron on
   W) by bisection.  This condition is not linear in V_W.
"""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def land(args):
    cfg_path, vw, n, threads = args
    import torch
    torch.set_num_threads(threads)
    torch.set_default_dtype(torch.float64)
    from firep import config as C, crossed as X
    cfg = C.load_with_overrides(cfg_path, ())
    planes = X.planes_from_config(cfg, potentials={"w": vw})
    faces = X.faces_from_config(cfg)
    m = X.CrossedField(planes, *faces)
    m.fit(n_per=2048, span=10.0)
    p = planes[0].pitch
    x = (np.arange(n) + 0.5) / n * p - 0.5 * p
    start = np.column_stack((x, np.full(n, 100.0), np.zeros(n)))
    L = X.drift(m, start)
    out = {k: float(np.mean(L.label == k)) for k in ("w", "v", "u", "g", "mesh")}
    return vw, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("figdir")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n", type=int, default=471)
    a = ap.parse_args()
    import torch
    torch.set_default_dtype(torch.float64)
    from firep import config as C, train as T
    from style import plt, WIRE, MESH, INK, MUTED, SERIES, macro, sig

    cfg = C.load_with_overrides(a.config, ("train.device=cpu", "train.precision=float64"))
    geom, model, dev, dt, sol = T.build(cfg)
    bl = model.baseline
    # Fixed surface points: 256 angles per wire.
    th = 2 * np.pi * (np.arange(256) + 0.5) / 256
    xy = np.vstack([np.column_stack((c.x + c.radius * np.cos(th), c.y + c.radius * np.sin(th)))
                    for c in geom.conductors])
    which = np.repeat(np.arange(len(geom.conductors)), len(th))
    names = [c.electrode for c in geom.conductors]
    xyt = torch.as_tensor(xy)
    A = bl.basis(xyt)
    ramp = bl.ramp(xyt[:, 1:2])[:, 0].numpy()
    vg, vc = geom.v_ground, geom.v_cathode

    # Unit right-hand sides: wire j at 1 V; the faces' ramp with wires at 0.
    rhs = [np.where(which == j, 1.0, 0.0) for j in range(len(names))]
    rhs.append(-(vg + (vc - vg) * ramp))
    Bm = torch.as_tensor(np.column_stack(rhs))
    unit = torch.linalg.lstsq(A, Bm, driver="gelsd").solution.numpy()   # (ncols, nrhs)
    pots = np.array([c.potential for c in geom.conductors])
    iw = names.index("w")
    ncond = len(names)
    # Column of the W monopole: basis order is [monopoles..., x-dipoles..., y-dipoles...].
    cw_col, cv_col = iw, names.index("v")

    def coeff_super(vw):
        v = pots.copy()
        v[iw] = vw
        return unit[:, :ncond] @ v + unit[:, ncond]

    grid = np.column_stack((np.random.default_rng(1).uniform(geom.xlo, geom.xhi, 20000),
                            np.random.default_rng(2).uniform(-4.5, 30.0, 20000)))
    r = np.min([np.hypot(grid[:, 0] - c.x, grid[:, 1] - c.y) for c in geom.conductors], axis=0)
    grid = torch.as_tensor(grid[r > 0.1])
    Ag = bl.basis(grid).numpy()
    lin = bl.linear_part(grid)[:, 0].numpy()

    scan = np.linspace(-80.0, 20.0, 21)
    diffs, cw_direct, cv_direct = [], [], []
    for vw in scan:
        tgt = pots.copy()
        tgt[iw] = vw
        b = tgt[which] - (vg + (vc - vg) * ramp)
        direct = torch.linalg.lstsq(A, torch.as_tensor(b[:, None]), driver="gelsd").solution.numpy()[:, 0]
        sup = coeff_super(vw)
        diffs.append(float(np.abs(Ag @ (direct - sup)).max()))
        cw_direct.append(direct[cw_col])
        cv_direct.append(direct[cv_col])
    c0, c1 = coeff_super(0.0)[cw_col], coeff_super(1.0)[cw_col] - coeff_super(0.0)[cw_col]
    v_zero_charge = -c0 / c1
    vline = np.linspace(-80, 20, 201)

    # Landing against V_W, then bisection for the floating equilibrium.
    jobs = [(a.config, float(v), a.n, 1) for v in np.arange(-70.0, 10.01, 2.5)]
    with ProcessPoolExecutor(a.threads) as ex:
        res = dict(ex.map(land, jobs))
    vs = np.array(sorted(res))
    lo, hi = -80.0, 0.0      # W collects at 0 V, nothing at -80 V
    for v in vs:
        if res[v]["w"] > 0:
            hi = v
            break
    for v in vs[::-1]:
        if res[v]["w"] == 0 and v < hi:
            lo = v
            break
    while hi - lo > 0.25:
        mid = 0.5 * (lo + hi)
        _, f = land((a.config, mid, a.n, a.threads))
        if f["w"] > 0:
            hi = mid
        else:
            lo = mid
    v_float = 0.5 * (lo + hi)
    print("zero-charge V_W", v_zero_charge, "floating", v_float, flush=True)

    out = Path(a.figdir)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axs[0]
    cw_line = [coeff_super(v)[cw_col] for v in vline]
    cv_line = [coeff_super(v)[cv_col] for v in vline]
    ax.plot(vline, cw_line, color=WIRE["w"], label="W, superposition")
    ax.plot(scan, cw_direct, "o", color=WIRE["w"], ms=4, mfc="none", label="W, direct fit")
    ax.plot(vline, cv_line, color=WIRE["v"], label="V, superposition")
    ax.plot(scan, cv_direct, "o", color=WIRE["v"], ms=4, mfc="none", label="V, direct fit")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.axvline(v_zero_charge, color=INK, ls=":", lw=0.9)
    ax.axvline(v_float, color=INK, ls="--", lw=0.9)
    ax.set_xlabel("$V_W$ [V]")
    ax.set_ylabel("line charge $c = \\lambda/2\\pi\\varepsilon_0$ [V]")
    ax.legend(fontsize=6.5, loc="center right")
    ax = axs[1]
    for k, col, lab in (("w", WIRE["w"], "W"), ("v", WIRE["v"], "V"), ("mesh", MESH, "mesh"),
                        ("u", WIRE["u"], "U")):
        ax.plot(vs, [100 * res[v][k] for v in vs], "o-", color=col, ms=3, label=lab)
    ax.axvline(v_zero_charge, color=INK, ls=":", lw=0.9, label="$c_W = 0$")
    ax.axvline(v_float, color=INK, ls="--", lw=0.9, label="no W landing")
    ax.set_xlabel("$V_W$ [V]")
    ax.set_ylabel("electrons landing [%]")
    ax.legend(fontsize=6.5, loc="center right")
    fig.tight_layout()
    fig.savefig(out / "param.pdf")

    lines = [macro("paSuperDiff", "$" + sig(max(diffs), 2) + "$"),
             macro("paZeroCharge", f"{v_zero_charge:.1f}"),
             macro("paFloat", f"{v_float:.1f}"),
             macro("paSlope", sig(c1, 3)), macro("paCwZero", sig(c0, 3)),
             macro("paNrhs", str(unit.shape[1])), macro("paNcols", str(unit.shape[0])),
             macro("paNe", str(a.n)),
             macro("paWzero", f"{100 * res[0.0]['w']:.1f}"),
             macro("paMeshFloat", f"{100 * res[min(vs, key=lambda v: abs(v - v_float))]['mesh']:.1f}")]
    (out / "param.tex").write_text("\n".join(lines) + "\n")
    (out / "param.json").write_text(json.dumps(dict(zero_charge=v_zero_charge, vfloat=v_float,
                                                    super_diff=max(diffs), landing={str(k): v for k, v in res.items()}), indent=1))


if __name__ == "__main__":
    main()
