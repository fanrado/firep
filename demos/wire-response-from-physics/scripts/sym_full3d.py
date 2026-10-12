#!/usr/bin/env python3
"""Full 3D W weighting potential for two supercell sizes (basis B_c only).

    sym_full3d.py CONFIG OUT.npz --images 21,41 [--device cuda:0]

For each N, wires m + jN of the W plane share a right-hand side (column 0:
wire 0 and its images every N pitches).  The fit region and the mode
resolution scale with the supercell (2N pitches across and along), as in the
16-wire solves of the quasi-3D note.  The potential is sampled across W at
several heights and, at each, at heights z along W over one U/V crossing
period, so the comparison can be averaged along the wire.
"""
import argparse
import json
import math
import time

import numpy as np
import torch

ANGLES = {"u": -35.707, "v": 35.707}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--images", default="21,41")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    from firep import config as C, crossed as X, wires3d as W

    cfg = C.load_with_overrides(a.config, ())
    planes = X.planes_from_config(cfg, angles=ANGLES)
    faces = X.faces_from_config(cfg)
    p = 4.71
    period = p / math.sin(math.radians(35.707))
    xs = np.linspace(0.0, 10.5 * p, 211)
    ys = np.array([1.0, 3.0, 7.0, 12.0, 20.0, 35.0, 60.0, 100.0])
    zs = (np.arange(12) + 0.5) * period / 12
    Y, Z, Xg = np.meshgrid(ys, zs, xs, indexing="ij")
    pts = np.column_stack((Xg.ravel(), Y.ravel(), Z.ravel()))
    out, info = {}, {}
    for N in (int(s) for s in a.images.split(",")):
        t0 = time.time()
        span = N * p
        m = W.Wires3D.for_problem(planes, faces, W.Problem("weighting", "w", N), 2.2, 3,
                                  device=a.device, resolution=2 * span)
        region = dict(angle=0.0, u=(-span, span), v=(-span, span))
        err = m.fit(n_per=max(16000, 2 * m.ncols), region=region)
        phi = m.potential(pts, block=1024)[:, 0].reshape(Y.shape)
        out[f"phi{N}"] = phi
        info[N] = dict(describe=m.describe(), ncols=int(m.ncols), err=err, wall=time.time() - t0)
        print(N, info[N], flush=True)
        del m
        torch.cuda.empty_cache()
    np.savez(a.out, x=xs, y=ys, z=zs, pitch=p, info=json.dumps(info), **out)


if __name__ == "__main__":
    main()
