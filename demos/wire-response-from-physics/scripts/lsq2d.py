#!/usr/bin/env python3
"""Wire-surface error of the least-squares basis B_c alone, for a 2D run.

    lsq2d.py RUN.pt [RUN.pt ...]

firep trains the basis coefficients together with the network, so the
basis stored in a checkpoint is not the least-squares fit.  This refits it
(float64, NTHETA evenly spaced points per wire) and measures it on a finer,
offset set of angles.  Writes RUN.lsq.json next to each checkpoint.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

NFIT, NEVAL = 256, 1024


def main():
    from firep import train as T
    torch.set_default_dtype(torch.float64)
    for path in sys.argv[1:]:
        cfg, geom, model, sol = T.load(path, "cpu")
        model = model.double()
        bl = model.baseline
        trained = bl.coeff.detach().clone()

        def ring(n, off):
            th = 2 * np.pi * (np.arange(n) + off) / n
            xy = np.vstack([np.column_stack((c.x + c.radius * np.cos(th), c.y + c.radius * np.sin(th)))
                            for c in geom.conductors])
            return torch.as_tensor(xy), torch.as_tensor(np.repeat(geom.cv, n)), th

        xy, v, _ = ring(NFIT, 0.0)
        rms_fit = bl.warm_start(xy, v)
        xy, v, _ = ring(NEVAL, 0.5)
        with torch.no_grad():
            e = (bl(xy)[:, 0] - v).numpy().reshape(len(geom.conductors), NEVAL)
        planes = {}
        for i, c in enumerate(geom.conductors):
            planes.setdefault(c.electrode, []).append(i)
        out = {k: dict(rms=float(np.sqrt(np.mean(e[idx] ** 2))), max=float(np.abs(e[idx]).max()))
               for k, idx in planes.items()}
        out["all"] = dict(rms=float(np.sqrt(np.mean(e ** 2))), max=float(np.abs(e).max()))
        rel = float((torch.linalg.norm(trained - bl.coeff) / torch.linalg.norm(bl.coeff)).item())
        res = dict(wires=out, fit_rms=rms_fit, coeff_change=rel)
        Path(path).with_suffix(".lsq.json").write_text(json.dumps(res, indent=1))
        print(path, f"{out['all']['rms']:.4g}", f"coeff change {rel:.2e}", flush=True)


if __name__ == "__main__":
    main()
