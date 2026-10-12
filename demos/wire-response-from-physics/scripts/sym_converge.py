#!/usr/bin/env python3
"""Convergence of the 2D aligned weighting potential with the number of wires
in the periodic cell (analytic basis only).

    sym_converge.py WEIGHT_CONFIG OUT.npz [--wires 21,41,81,161] [--plane w]

For each N the cell holds N wires per plane with periodic images every N
pitches; the basis is fitted (128 evenly spaced points per wire) and the
weighting potential sampled across the plane at several heights, out to 10.5
pitches from the sensing wire.  Differences between successive N show how
fast the image contribution dies away.
"""
import argparse
import json

import numpy as np
import torch

PITCH = 4.71
YS = [3.0, 20.0, 50.0, 100.0, 150.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--wires", default="21,41,81,161")
    ap.add_argument("--plane", default="w")
    ap.add_argument("--nfit", type=int, default=128)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    from firep import config as C, train as T
    xs = np.linspace(0.0, 10.5 * PITCH, 211)
    out, info = {}, {}
    for n in (int(s) for s in a.wires.split(",")):
        half = 0.5 * n * PITCH
        sets = [f"domain.bounds.x=[{-half},{half}]", f"problem.weighting.electrode={a.plane}",
                "train.device=cpu", "train.precision=float64"] + \
               [f"electrodes.{i}.lattice.count={n}" for i in range(4)]
        cfg = C.load_with_overrides(a.config, tuple(sets))
        geom, model, dev, dt, sol = T.build(cfg)
        th = 2 * np.pi * (np.arange(a.nfit) + 0.5) / a.nfit
        xy = np.vstack([np.column_stack((c.x + c.radius * np.cos(th), c.y + c.radius * np.sin(th)))
                        for c in geom.conductors])
        rms = model.baseline.warm_start(torch.as_tensor(xy), torch.as_tensor(np.repeat(geom.cv, a.nfit)))
        sense = next(c for c in geom.conductors if c.potential != 0.0)
        phi = np.empty((len(YS), len(xs)))
        with torch.no_grad():
            for i, y in enumerate(YS):
                p = np.column_stack((sense.x + xs, np.full_like(xs, y)))
                phi[i] = model.baseline(torch.as_tensor(p))[:, 0].numpy()
        out[f"phi{n}"] = phi
        info[n] = dict(fit_rms=rms, columns=int(model.baseline.ncols))
        print(n, info[n], flush=True)
    np.savez(a.out, x=xs, y=np.array(YS), pitch=PITCH, info=json.dumps(info), **out)


if __name__ == "__main__":
    main()
