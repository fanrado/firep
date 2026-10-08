#!/usr/bin/env python3
"""The floating W potential of the bad APA in four field models.

    quasi3d_vfloat.py scan   CONFIG OUT.json --model M [--mesh MM] [--vw-list ...]
    quasi3d_vfloat.py bisect CONFIG OUT.json --model M [--mesh MM]

A floating W charges until it collects no more electrons, so its equilibrium
potential is the least negative V_W at which no electron lands on W.  Models:

aligned  firep's 2D cell (every plane over the W wire);
slice    2D phase slices: U and V shifted to their positions at height z
         along W wire m (8 wires x 12 heights);
crossed  3D, one uniform periodic row per plane (firep.crossed);
full3d   3D with Bloch-modulated rows (firep.wires3d; GPU).

``--mesh`` puts the mesh that distance below W (mm); the default is the
config's.  The same electrons are used at every V_W, so the scan is smooth and
the bisection is of a monotone step.  The resolution is one electron in the
sample (reported as ``nsample``).
"""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ANGLES = {"u": -35.707, "v": 35.707}


def _torch(device="cpu", threads=None):
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_default_dtype(torch.float64)
    if threads:
        torch.set_num_threads(threads)
    return torch


def load(config, mesh, vw, angles):
    from firep import config as C, crossed as X
    sets = (f"domain.bounds.y=[{-abs(mesh)},204.71]",) if mesh else ()
    cfg = C.load_with_overrides(config, sets)
    planes = X.planes_from_config(cfg, angles=angles, potentials={"w": vw})
    return planes, X.faces_from_config(cfg)


def _slice_job(args):
    config, mesh, vw, m, z, nu = args
    _torch("cpu", 1)
    from firep import crossed as X
    planes, faces = load(config, mesh, vw, ANGLES)
    off = X.slice_offsets(planes, "w", m, z)
    model = X.CrossedField(X.aligned(planes, {k: float(v) for k, v in off.items()}), *faces)
    model.fit(n_per=1024, span=10.0)
    p = next(q.pitch for q in planes if q.name == "w")
    u = -0.5 + (np.arange(nu) + 0.5) / nu
    land = X.drift(model, np.column_stack((u * p, np.full(nu, 100.0), np.zeros(nu))))
    return land.label


class Model:
    """W-landing fraction of a fixed electron sample at any V_W."""

    def __init__(self, name, config, mesh, nsample, jobs, device):
        self.name, self.config, self.mesh = name, config, mesh
        self.jobs, self.device = jobs, device
        p = 4.71
        zper = p / math.sin(math.radians(ANGLES["v"]))
        rng = np.random.default_rng(7)
        if name == "aligned":
            n = 942
            x = (-0.5 + (np.arange(n) + 0.5) / n) * p
            self.starts = np.column_stack((x, np.full(n, 100.0), np.zeros(n)))
        elif name == "slice":
            self.slices = [(m, (j + 0.5) / 12 * zper) for m in range(8) for j in range(12)]
            self.nu = max(8, nsample // len(self.slices))
        else:
            x = rng.uniform(-0.5, 7.5, nsample) * p
            z = rng.uniform(0.0, zper, nsample)
            self.starts = np.column_stack((x, np.full(nsample, 100.0), z))

    def labels(self, vw):
        from firep import crossed as X, wires3d as W
        if self.name == "slice":
            tasks = [(self.config, self.mesh, vw, m, z, self.nu) for m, z in self.slices]
            with ProcessPoolExecutor(self.jobs) as ex:
                return np.concatenate(list(ex.map(_slice_job, tasks)))
        if self.name == "aligned":
            planes, faces = load(self.config, self.mesh, vw, {})
            model = X.CrossedField(X.aligned(planes), *faces)
            model.fit()
        elif self.name == "crossed":
            planes, faces = load(self.config, self.mesh, vw, ANGLES)
            model = X.CrossedField(planes, *faces)
            model.fit()
        else:
            planes, faces = load(self.config, self.mesh, vw, ANGLES)
            model = W.Wires3D.for_problem(planes, faces, W.Problem("drift"), device=self.device)
            model.fit(n_per=3000, region=dict(angle=0.0, u=(-40, 40), v=(-40, 40)))
        return X.drift(model, self.starts).label

    def fractions(self, vw):
        lab = self.labels(vw)
        names, counts = np.unique(lab, return_counts=True)
        return {str(k): int(c) for k, c in zip(names, counts)}, len(lab)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["scan", "bisect"])
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--model", required=True, choices=["aligned", "slice", "crossed", "full3d"])
    ap.add_argument("--mesh", type=float, default=None, help="mesh depth below W [mm]")
    ap.add_argument("--nsample", type=int, default=9216)
    ap.add_argument("--vw-list", default="-10,-15,-20,-25,-30,-35,-40,-42.5,-45,-47.5,-50,"
                                         "-52.5,-55,-57.5,-60,-65,-70,-80")
    ap.add_argument("--lo", type=float, default=-20.0)
    ap.add_argument("--hi", type=float, default=-200.0)
    ap.add_argument("--tol", type=float, default=0.25)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    _torch(a.device if a.model == "full3d" else "cpu", a.jobs)
    m = Model(a.model, a.config, a.mesh, a.nsample, a.jobs, a.device)
    out = dict(model=a.model, mesh=a.mesh)
    if a.cmd == "scan":
        rows = []
        for vw in [float(v) for v in a.vw_list.split(",")]:
            counts, n = m.fractions(vw)
            rows.append(dict(vw=vw, counts=counts, n=n))
            print(f"{a.model} V_W {vw:7.2f}: W {counts.get('w', 0)}/{n}", flush=True)
        out["scan"] = rows
    else:
        lo, hi = a.lo, a.hi
        clo, n = m.fractions(lo)
        chi, _ = m.fractions(hi)
        if clo.get("w", 0) == 0 or chi.get("w", 0) > 0:
            raise SystemExit(f"bad bracket: W {clo.get('w', 0)} at {lo}, {chi.get('w', 0)} at {hi}")
        steps = []
        while abs(hi - lo) > a.tol:
            mid = 0.5 * (lo + hi)
            c, _ = m.fractions(mid)
            steps.append(dict(vw=mid, counts=c))
            print(f"{a.model} mesh {a.mesh}: V_W {mid:8.3f}: W {c.get('w', 0)}", flush=True)
            if c.get("w", 0) > 0:
                lo = mid
            else:
                hi = mid
        out.update(vfloat=hi, bracket=[lo, hi], nsample=n, steps=steps)
        print(f"{a.model} mesh {a.mesh}: floating V_W = {hi:.2f} V", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
