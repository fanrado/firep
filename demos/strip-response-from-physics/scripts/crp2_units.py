#!/usr/bin/env python3
"""Unit drift solutions of one model, from which any set of electrode
voltages and drift field follows by superposition.

    crp2_units.py MODEL OUT.npz [--device cuda:0]

MODEL: nofr4 (3D, uniform permittivity: the fitted single layers, h = 0.025,
H = 0.05 mm) or fr4 (3D with the FR4 boards: finite volumes, h = 0.05 mm).

The drift potential is linear in the potentials of the four layers and of
the cathode face (the lower face is grounded):

    Phi = sum_P V_P Phi_P + V_cathode Phi_cathode,

where Phi_P has layer P at 1 V and everything else at 0, and Phi_cathode
the cathode at 1 V and all copper at 0.  OUT holds the five unit solutions:
for nofr4 each sheet's coarse density coefficients, for fr4 the nodal
potentials (single precision) and the grid.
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

UNITS = [p.name for p in P.PLANES] + ["cathode"]


def spectral_units(device, h=0.025, H=0.05, iters=6000):
    st = P.build("nofr4", "drift", h, H, device=device)
    out, meta = {}, {}
    for name in UNITS:
        for sh, L in zip(st.sheets, st.layers):
            sh.target = torch.where(sh.rows, torch.full_like(sh.target, 1.0 if L.name == name else 0.0),
                                    torch.zeros_like(sh.target))
        st.v_lo, st.v_hi = 0.0, (1.0 if name == "cathode" else 0.0)
        st.ramp_rows = [float(st.green.ramp(torch.tensor(s.y), st.v_lo, st.v_hi)) for s in st.sheets]
        st.u = [torch.zeros_like(u) for u in st.u]
        t0 = time.time()
        f = st.fit(iters=iters, tol=1e-13)
        for i, u in enumerate(st.u):
            out[f"{name}_u{i}"] = u.cpu().numpy()
        meta[name] = dict(rms=f.residual_rms, iterations=f.iterations, s=time.time() - t0)
        print(json.dumps({"unit": name, **meta[name]}), flush=True)
    return out, dict(model="nofr4", h=h, H=H, units=meta)


def fv_units(device, h=0.05):
    import fv
    out, meta = {}, {}
    for name in UNITS:
        t0 = time.time()
        pot = {p.name: (1.0 if p.name == name else 0.0) for p in P.PLANES}
        sol = fv.solve("drift", "fr4", h, device=device, potentials=pot, v_hi=1.0 if name == "cathode" else 0.0)
        out[name] = sol.V.float().cpu().numpy()
        meta[name] = dict(iterations=sol.iterations, rel_residual=sol.rel_residual, s=time.time() - t0)
        geo = dict(theta=sol.theta, Lx=sol.Lx, Lz=sol.Lz, hx=sol.hx, hz=sol.hz)
        out["y"] = sol.y
        print(json.dumps({"unit": name, **meta[name]}), flush=True)
        del sol
        torch.cuda.empty_cache()
    return out, dict(model="fr4", h=h, units=meta, **geo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["nofr4", "fr4"])
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    arrays, meta = (spectral_units if a.model == "nofr4" else fv_units)(a.device)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, meta=json.dumps(meta), **arrays)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
