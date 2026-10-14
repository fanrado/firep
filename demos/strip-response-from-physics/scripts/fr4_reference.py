#!/usr/bin/env python3
"""How well the finite-volume FR4 solution is known, and how large the holes'
effect is, at the probes of fr4_siren.py.

    fr4_reference.py FR4_DRIFT.npz OUT.json [--device cuda:0]

Compares, by region: the saved solution (h = 0.05 mm) with one at h = 0.1 mm
(discretisation), and with the finite-volume solution for solid boards at
h = 0.05 mm (the holes' effect, without the spectral basis).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fv  # noqa: E402
from fr4_siren import probe_set  # noqa: E402


def at(sol, pts, dev):
    return fv.FVVolume(sol, dtype=torch.float64).potential(
        torch.as_tensor(pts, device=dev, dtype=torch.float64)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fr4")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    dev = torch.device(a.device)
    probes = probe_set()
    allp = np.vstack(list(probes.values()))
    z = np.load(a.fr4)
    m = json.loads(str(z["meta"]))
    ref = fv.FVSolution("drift", "fr4", m["theta"], m["Lx"], m["Lz"], m["hx"], m["hz"], z["y"],
                        torch.as_tensor(z["V"], device=dev, dtype=torch.float64), m["iterations"], m["rel_residual"])
    v0 = at(ref, allp, dev)
    del ref
    out = {}
    for name, medium, h in (("coarse", "fr4", 0.1), ("solid", "fr4solid", 0.05)):
        sol = fv.solve("drift", medium, h, device=dev)
        d = at(sol, allp, dev) - v0
        del sol
        torch.cuda.empty_cache()
        out[name] = {}
        i = 0
        for k, p in probes.items():
            dd = d[i:i + len(p)]
            out[name][k] = dict(rms=float(np.sqrt(np.mean(dd * dd))), mean=float(dd.mean()))
            i += len(p)
        print(json.dumps({name: {k: round(v["rms"], 3) for k, v in out[name].items()}}), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
