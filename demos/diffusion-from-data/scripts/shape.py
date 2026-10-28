#!/usr/bin/env python3
"""Why the response shape changes with the drift field: the method-1
intercept of response variants that isolate the geometry model, the
conductor behind W and the wire basis.

    shape.py OUT.json --resp VARIANT/RUN=SPEC ... [--dl 4.0] [--dt 8.8]
                      [--temperature 88.4]

SPEC is a Wire-Cell response file (.json.bz2) or an fr.py npz.  For each
response: sigma_0^2 of the raw Gaussian fit and the FWHM, fitted against
drift time exactly as scan.py does (noise-free, Wire-Cell transport), and,
for an npz, the mean charge induced on the whole W plane by an electron
collected on W while it is still above the U plane.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward as F  # noqa: E402
import sbnd  # noqa: E402
from scan import LGRID, linfit, dl_from_slope, widths_raw  # noqa: E402

Y_U = 6.0   # U plane height above W [mm]


def above_u(path):
    """Mean whole-plane W charge induced before the electron passes U."""
    d = np.load(path)
    ok = d["label"] == "w"
    q = d["Q"][ok].astype(float).sum(axis=1)
    q -= q[:, :1]
    i = np.argmax(d["y"][ok] < Y_U + sbnd.RADIUS, axis=1)
    return float(q[np.arange(len(i)), i].mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--resp", nargs="+", required=True)
    ap.add_argument("--dl", type=float, default=4.0)
    ap.add_argument("--dt", type=float, default=8.8)
    ap.add_argument("--temperature", type=float, default=88.4)
    a = ap.parse_args()
    T = a.temperature
    tr = F.Transport(d_long=a.dl, d_tran=a.dt)
    rows = []
    for item in a.resp:
        key, spec = item.split("=", 1)
        variant, run = key.split("/")
        fr = F.load_response(spec)
        v = F.bulk_speed(fr, tr, T)
        td = (LGRID - sbnd.RESPONSE_PLANE) / v
        row = dict(variant=variant, run=run, spec=spec, v=v)
        for est in ("gaus", "fwhm"):
            s2 = np.array([widths_raw(fr, tr, T, est, L=L) for L in LGRID])
            s0, slope, _ = linfit(td, s2)
            row[est] = dict(sigma0_sq=s0, dl=dl_from_slope(slope, v))
        if spec.endswith(".npz"):
            row["q_above_u"] = above_u(spec)
        rows.append(row)
        print(json.dumps(row), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(dl_true=a.dl, rows=rows), indent=1))


if __name__ == "__main__":
    main()
