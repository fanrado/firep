#!/usr/bin/env python3
"""The floating W potential of the bad APA in Garfield's 2D cell.

    garfield_vfloat.py OUT.json [--lo -20] [--hi -80] [--tol 0.25]
                       [--from 1.6] [--step 0.005] [--jobs 48]

A floating W charges until it collects no more electrons, so its equilibrium
is the least negative V_W at which no impact lands on W.  Only impacts near
half pitch can (``--from`` .. p/2, in ``--step``); an impact counts as
collected when the nearest W wire's net charge, scaled by convert-garfield's
-n, is below -0.5 electron.  Same definition as quasi3d_vfloat.py, so the
number compares with firep's.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import garfield_run as GR

NORM = 0.49549801


def collected(vw, imp, jobs):
    tab = GR.run_table(imp, vw, jobs=jobs)
    cur, t = tab["current"], tab["time"]
    q = cur[2, cur.shape[1] // 2].sum(-1) * (t[1] - t[0]) * NORM
    return int(np.sum(q < -0.5)), [float(x) for x in imp[q < -0.5]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--lo", type=float, default=-20.0)
    ap.add_argument("--hi", type=float, default=-80.0)
    ap.add_argument("--tol", type=float, default=0.25)
    ap.add_argument("--from", dest="xfrom", type=float, default=1.6)
    ap.add_argument("--step", type=float, default=0.005)
    ap.add_argument("--jobs", type=int, default=48)
    a = ap.parse_args()
    n = int(round((GR.PITCH / 2 - a.xfrom) / a.step))
    imp = np.round(GR.PITCH / 2 - np.arange(n + 1)[::-1] * a.step, 6)
    lo, hi = a.lo, a.hi
    nlo, _ = collected(lo, imp, a.jobs)
    nhi, _ = collected(hi, imp, a.jobs)
    if nlo == 0 or nhi > 0:
        raise SystemExit(f"bad bracket: {nlo} collected at {lo}, {nhi} at {hi}")
    steps = [dict(vw=lo, n=nlo), dict(vw=hi, n=nhi)]
    while abs(hi - lo) > a.tol:
        mid = 0.5 * (lo + hi)
        nc, where = collected(mid, imp, a.jobs)
        steps.append(dict(vw=mid, n=nc, impacts=where))
        print(f"V_W {mid:8.3f}: {nc} impacts collected on W {where}", flush=True)
        if nc > 0:
            lo = mid
        else:
            hi = mid
    out = dict(model="garfield aligned 2D", vfloat=hi, bracket=[lo, hi], step=a.step,
               impacts=[float(imp[0]), float(imp[-1])], steps=steps)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"garfield floating V_W = {hi:.2f} V")


if __name__ == "__main__":
    main()
