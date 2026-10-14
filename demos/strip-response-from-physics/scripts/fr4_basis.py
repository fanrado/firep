#!/usr/bin/env python3
"""The bound-charge treatment of the holes in the FR4 boards (the attempted
analytic part of the FR4 model), checked three ways.

    fr4_basis.py OUT.json [--device cuda:0]

1. Equal permittivities (board = hole): the bound charges must vanish.
2. The basis with the real holes against the finite-volume solution, for 8
   and 24 wall sheets per board (h = 0.05, H = 0.1 mm): RMS difference by
   region, after matching the potential at 30 mm.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdvd as P  # noqa: E402
import fv  # noqa: E402
import convergence as CV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    res = {}
    eps0 = P.EPS_FR4
    P.EPS_FR4 = P.EPS_LAR
    st = P.build("fr4", "drift", 0.05, 0.1, device=a.device)
    f = st.fit(iters=3000, tol=1e-12)
    q = st.charges()
    cu = sum(abs(v) for k, v in q.items() if k in ("shield", "u", "v", "w"))
    bound = sum(abs(v) for k, v in q.items() if k.startswith(("cap", "wall")))
    res["equal_eps"] = dict(copper_rms=f.residual_rms, flux_rms=f.flux_rms, bound_over_copper=bound / cu)
    print(json.dumps(res["equal_eps"]), flush=True)
    P.EPS_FR4 = eps0
    del st
    torch.cuda.empty_cache()
    rng = np.random.default_rng(3)
    p3 = CV.probes3d(300, rng)
    allp = np.vstack(list(p3.values()))
    sol = fv.solve("drift", "fr4", 0.05, device=a.device)
    vfv = CV.fv_at(sol, allp)
    vfv30 = float(sol.V[int(np.argmin(np.abs(sol.y - 30.0)))].mean())
    del sol
    torch.cuda.empty_cache()
    res["holes"] = []
    for nw in (8, 24):
        st = P.build("fr4", "drift", 0.05, 0.1, device=a.device, n_wall=nw, table_dtype=torch.float32)
        f = st.fit(iters=3000, tol=1e-12)
        off = float(st.plane(30.0).mean()) - vfv30
        d = vfv - (st.at(allp[:, 0], allp[:, 1], allp[:, 2]) - off)
        out = dict(n_wall=nw, copper_rms=f.residual_rms, flux_rms=f.flux_rms)
        i = 0
        for k, p in p3.items():
            dd = d[i:i + len(p)]
            out[k] = float(np.sqrt(np.mean(dd * dd)))
            i += len(p)
        res["holes"].append(out)
        print(json.dumps(out), flush=True)
        del st
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
