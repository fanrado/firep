#!/usr/bin/env python3
"""Which W wire collects?  Crossed-model electrons landing on a neighbour.

    quasi3d_transfer.py CONFIG OUT.json [--n 20000] [--bins 10]

For the nominal (good) APA every electron lands on W.  In the aligned 2D
model it lands on the W wire nearest its start at y = 100 mm.  With U and V
crossing W it need not.  This traces electrons from random (x, z) in both
models and reports the fraction collected by a W wire other than the nearest
one, against the start impact.
"""
import argparse
import json
import math
import os

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch  # noqa: E402

from firep import config as C, crossed as X  # noqa: E402

ANGLES = {"u": -35.707, "v": 35.707}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(a.jobs)
    cfg = C.load_with_overrides(a.config, ())
    out = {}
    for name, ang in (("aligned", {"u": 0.0, "v": 0.0}), ("crossed", ANGLES)):
        planes = X.planes_from_config(cfg, angles=ang)
        model = X.CrossedField(planes, *X.faces_from_config(cfg))
        model.fit()
        p = next(q.pitch for q in planes if q.name == "w")
        zper = p / math.sin(math.radians(ANGLES["v"]))
        rng = np.random.default_rng(1)
        x = rng.uniform(-0.5, 7.5, a.n) * p
        z = rng.uniform(0.0, zper, a.n)
        land = X.drift(model, np.column_stack((x, np.full(a.n, 100.0), z)))
        on_w = land.label == "w"
        start = np.round(x / p)
        moved = on_w & (np.round(land.end[:, 0] / p) != start)
        u = x / p - start
        edges = np.linspace(-0.5, 0.5, a.bins + 1)
        b = np.clip(np.digitize(u, edges) - 1, 0, a.bins - 1)
        out[name] = dict(on_w=float(on_w.mean()), moved=float(moved.mean()),
                         moved_by_bin=[float(moved[b == i].mean()) for i in range(a.bins)],
                         edges=edges.tolist())
        print(name, out[name], flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
