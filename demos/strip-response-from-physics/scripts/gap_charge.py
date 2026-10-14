#!/usr/bin/env python3
"""The spurious charge of B_c in the gaps of the copper planes.

    gap_charge.py OUT.json SOLUTION.npz [SOLUTION.npz ...] [--device cuda:0]

Each sheet's density is a finite Fourier series that takes the fitted values
at the fine-grid nodes: zero at nodes off the copper, but not between them.
For each layer this evaluates the series at the half-way points (by zero
padding the spectrum to a grid twice as fine) and reports the RMS density at
the off-node points off the copper, by distance from the nearest copper, as a
fraction of the RMS density on the copper interior.  It also estimates the
potential that charge makes: a density alternating at the grid's highest
wavenumber k = pi/h with RMS s has the potential s/(2 eps k) on the plane,
falling as exp(-k |y|) away from it.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdvd as P  # noqa: E402
import solve as SV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("solutions", nargs="+")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    res = {}
    for path in a.solutions:
        st, meta = SV.load(path, a.device)
        n1, n2 = st.cell.n1, st.cell.n2
        h = st.h
        kN = math.pi / h
        bins = [(0.0, h), (h, 4 * h), (4 * h, 0.2), (0.2, math.inf)]
        out = dict(h=h, layers={})
        for i, L in enumerate(st.layers):
            F = torch.fft.fft2(st.density(st.u[i], i))
            m1, m2 = 2 * n1, (2 * n2 if n2 > 1 else 1)
            G = torch.zeros((m1, m2), dtype=F.dtype, device=F.device)
            k1 = torch.fft.fftfreq(n1, 1 / n1).long()
            k2 = torch.fft.fftfreq(n2, 1 / n2).long()
            G[k1[:, None] % m1, k2[None, :] % m2] = F
            u = (torch.fft.ifft2(G).real * (m1 * m2) / (n1 * n2)).cpu().numpy()
            S, T = np.meshgrid(np.arange(m1) / m1, np.arange(m2) / m2, indexing="ij")
            E = st.cell.E
            sd = L.sdf(S * E[0, 0] + T * E[1, 0], S * E[0, 1] + T * E[1, 1])
            node = np.zeros((m1, m2), bool)
            node[::2, ::(2 if m2 > 1 else 1)] = True
            cu = float(np.sqrt(np.mean(u[sd < -2 * h] ** 2)))
            rows = []
            for lo, hi in bins:
                m = (sd > lo) & (sd <= hi) & ~node
                s = float(np.sqrt(np.mean(u[m] ** 2)))
                v0 = s / (2 * P.EPS_LAR * kN)
                rows.append(dict(lo=lo, hi=hi, rms=s, frac=s / cu, v_plane=v0, v_at_h=v0 * math.exp(-kN * h)))
            out["layers"][L.name] = dict(copper_rms=cu, bins=rows)
            print(json.dumps({"solution": meta["model"], "layer": L.name,
                              "frac": [round(r["frac"], 4) for r in rows],
                              "v_plane": [round(r["v_plane"], 4) for r in rows]}), flush=True)
        res[meta["model"]] = out
        del st
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
