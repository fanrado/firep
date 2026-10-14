#!/usr/bin/env python3
"""Parameterised solutions of the PDVD drift problem (3D, uniform
permittivity, basis only).

    param.py OUT.json [--h 0.05] [--n 1500] [--device cuda:0]

1. Superposition.  The fit is linear in the electrode voltages, so it is
   solved once per unit problem (one layer at 1 V, every other conductor and
   both faces at 0; and the faces at their potentials with all copper at 0).
   Any set of voltages is then a sum of those coefficients.  Compared with a
   direct fit at a changed set of voltages.
2. Landing against V_W and against V_V, from the superposed coefficients
   (no refit): the fraction of electrons from y = 100 mm on each electrode.
3. Landing against the hole radius, a geometric parameter: refitted at each
   value.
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

YS = np.unique(np.r_[np.linspace(-10, -1, 37), np.arange(-1, 18.0, 0.02), np.linspace(18, 40, 45),
                     np.linspace(40, 110, 36)])


def unit_stacks(h, H, device, iters):
    """The coefficients of each unit problem (dict name -> list of u)."""
    st = P.build("nofr4", "drift", h, H, device=device)
    base_v = [sh.target.clone() for sh in st.sheets]
    units = {}
    for name in [p.name for p in P.PLANES] + ["faces"]:
        for sh, L in zip(st.sheets, st.layers):
            sh.target = torch.where(sh.rows, torch.full_like(sh.target, 1.0 if L.name == name else 0.0),
                                    torch.zeros_like(sh.target))
        st.v_lo, st.v_hi = (0.0, P.V_CATHODE) if name == "faces" else (0.0, 0.0)
        st.ramp_rows = [float(st.green.ramp(torch.tensor(s.y), st.v_lo, st.v_hi)) for s in st.sheets]
        st.u = [torch.zeros_like(u) for u in st.u]
        f = st.fit(iters=iters, tol=1e-13)
        units[name] = ([u.clone() for u in st.u], f.residual_rms)
        print(json.dumps({"unit": name, "rms": f.residual_rms, "iterations": f.iterations}), flush=True)
    for sh, t in zip(st.sheets, base_v):
        sh.target = t
    return st, units


def superpose(st, units, volts):
    us = [sum(volts[n] * units[n][0][i] for n in volts if n != "faces") + units["faces"][0][i]
          for i in range(len(st.sheets))]
    st.u = us
    st.v_lo, st.v_hi = 0.0, P.V_CATHODE
    st._spec = None


def land(st, n, rng):
    vol = S.Volume(st, YS)
    e1, e2 = P.cell_vectors("nofr4", "drift")
    s, t = rng.uniform(size=n), rng.uniform(size=n)
    start = np.column_stack((s * e1[0] + t * e2[0], np.full(n, 100.0), s * e1[1] + t * e2[1]))
    layers = [S.Layer(p.name, p.y, P.layer_sdf(p, "nofr4"), None) for p in P.PLANES]
    r = S.trace(vol, start, boards=P.BOARDS, open_sdf=P.open_sdf("nofr4"), layers=layers,
                y_lo=P.Y_LO, y_hi=P.Y_HI)
    names, counts = np.unique(r.label, return_counts=True)
    del vol
    torch.cuda.empty_cache()
    return {str(k): float(100 * c / n) for k, c in zip(names, counts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--h", type=float, default=0.05)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    H = 2 * a.h
    rng = np.random.default_rng(11)
    res = {}
    st, units = unit_stacks(a.h, H, a.device, a.iters)
    nominal = {p.name: p.potential for p in P.PLANES}
    # 1. superposition against a direct fit at V_W = 800 V
    test = dict(nominal, w=800.0)
    superpose(st, units, test)
    pts = np.column_stack((rng.uniform(0, 15.3, 3000), rng.uniform(-5, 30, 3000), rng.uniform(0, 8.83, 3000)))
    v_sup = st.at(pts[:, 0], pts[:, 1], pts[:, 2])
    direct = P.build("nofr4", "drift", a.h, H, device=a.device)
    for sh, L in zip(direct.sheets, direct.layers):
        if L.name == "w":
            sh.target = torch.where(sh.rows, torch.full_like(sh.target, 800.0), sh.target)
    f = direct.fit(iters=a.iters, tol=1e-13)
    v_dir = direct.at(pts[:, 0], pts[:, 1], pts[:, 2])
    res["superposition"] = dict(max_diff=float(np.abs(v_sup - v_dir).max()),
                                rms_diff=float(np.sqrt(np.mean((v_sup - v_dir) ** 2))),
                                direct_rms=f.residual_rms, unit_rms={k: v[1] for k, v in units.items()})
    print(json.dumps(res["superposition"]), flush=True)
    del direct
    # 2. scans by superposition
    res["scan_w"], res["scan_v"] = [], []
    for vw in (0, 100, 200, 300, 400, 500, 600, 800, 1000, 1200, 1500):
        superpose(st, units, dict(nominal, w=float(vw)))
        res["scan_w"].append(dict(v=vw, landing=land(st, a.n, rng)))
        print(json.dumps({"vw": vw, **res["scan_w"][-1]["landing"]}), flush=True)
    for vv in (-300, -200, -100, 0, 100, 200, 300, 400, 600):
        superpose(st, units, dict(nominal, v=float(vv)))
        res["scan_v"].append(dict(v=vv, landing=land(st, a.n, rng)))
        print(json.dumps({"vv": vv, **res["scan_v"][-1]["landing"]}), flush=True)
    del st, units
    torch.cuda.empty_cache()
    # 3. hole radius (refit each)
    res["scan_r"] = []
    r0 = P.R_HOLE
    for R in (1.0, 1.125, 1.25, 1.375):
        P.R_HOLE = R
        st = P.build("nofr4", "drift", a.h, H, device=a.device)
        f = st.fit(iters=a.iters, tol=1e-12)
        q = st.charges()
        res["scan_r"].append(dict(R=R, rms=f.residual_rms, q_w=q["w"], landing=land(st, a.n, rng)))
        print(json.dumps(res["scan_r"][-1]), flush=True)
        del st
        torch.cuda.empty_cache()
    P.R_HOLE = r0
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
