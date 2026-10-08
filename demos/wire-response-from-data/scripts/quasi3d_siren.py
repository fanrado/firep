#!/usr/bin/env python3
"""Does the along-wire coupling matter?  A SIREN correction to the crossed field.

    quasi3d_siren.py CONFIG OUT.json --vw V [--vw V ...] [--steps N] [--device cuda]

The crossed-plane basis (``firep.crossed``) cannot hold a line charge that
varies along a wire, so it leaves a small error on the wire surfaces.  For
each W potential this fits the basis, trains a SIREN correction that removes
that error while staying harmonic and vanishing on the faces, and traces the
same electrons through both fields.  It reports the surface error before and
after, and the landing fractions with and without the correction.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from firep import config as C, crossed as X

ANGLES = {"u": -35.707, "v": 35.707}


def fractions(label):
    names, counts = np.unique(label, return_counts=True)
    return {str(k): float(c) / len(label) for k, c in zip(names, counts)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--vw", type=float, action="append", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--nu", type=int, default=96)
    ap.add_argument("--nz", type=int, default=12)
    ap.add_argument("--nwires", type=int, default=8)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    cfg = C.load_with_overrides(a.config, ())
    rows = []
    for vw in a.vw:
        planes = X.planes_from_config(cfg, angles=ANGLES, potentials={"w": vw})
        model = X.CrossedField(planes, *X.faces_from_config(cfg)).to(a.device)
        before = model.fit()
        p = next(q.pitch for q in planes if q.name == "w")
        zper = p / abs(math.sin(math.radians(ANGLES["v"])))
        u = -0.5 + (np.arange(a.nu) + 0.5) / a.nu
        z = (np.arange(a.nz) + 0.5) / a.nz * zper
        U, Z, M = np.meshgrid(u, z, np.arange(a.nwires), indexing="ij")
        start = np.column_stack(((M + U).ravel() * p, np.full(U.size, 100.0), Z.ravel()))
        t0 = time.time()
        base = X.drift(model, start)
        t_base = time.time() - t0
        t0 = time.time()
        hist = X.train_correction(model, steps=a.steps, lr=a.lr,
                                  log=lambda r: print(f"  V_W {vw}: {r}", flush=True))
        t_train = time.time() - t0
        after = model.surface_error()
        t0 = time.time()
        corr = X.drift(model, start)
        t_corr = time.time() - t0
        changed = float(np.mean(base.label != corr.label))
        dt = corr.time - base.time
        same = base.label == corr.label
        rows.append(dict(
            vw=vw, before=before, after=after, history=hist,
            fractions_base=fractions(base.label), fractions_corr=fractions(corr.label),
            changed=changed,
            dtime_rms_us=float(np.sqrt(np.mean(dt[same] ** 2))),
            seconds=dict(trace=t_base, train=t_train, trace_corrected=t_corr)))
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "history"}, indent=1),
              flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
