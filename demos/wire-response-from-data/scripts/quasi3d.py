#!/usr/bin/env python3
"""Quasi-3D landing maps for the PDHD wire planes: phase slices and crossed planes.

    quasi3d.py run CONFIG OUT.npz --model {aligned,slice,crossed} [--vw V] [grid opts]
    quasi3d.py vfloat CONFIG OUT.json --model {slice,crossed} [--lo -20 --hi -300]

Three models of the same wire stack (``firep.crossed``):

aligned
    firep's 2D cell: every plane at angle zero, every wire over the W wire.
slice
    2D cells in which U and V keep their own pitch but are shifted to where
    the real U and V wires sit at height ``z`` along the W wire ``m``.  One 2D
    solve per ``(m, z)``.
crossed
    the 3D stack: U and V at their stereo angles, every plane one exactly
    harmonic periodic row in its own frame, coefficients by least squares.

Electrons start at ``y = 100`` mm on a grid of ``(u, z, m)``: ``u`` the impact
across W wire ``m`` in pitches, ``z`` the distance along it.  ``run`` saves the
landing label and transit time of each, the starting position relative to
every plane's wires, and the wire-surface error of each solve.
"""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# Angles of the PDHD U and V wires from the W direction (wires file, anode 0).
ANGLES = {"u": -35.707, "v": 35.707}


def setup_torch(threads=None):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import torch
    torch.set_default_dtype(torch.float64)
    if threads:
        torch.set_num_threads(threads)
    return torch


def load_planes(config, vw, angles):
    from firep import config as C, crossed as X
    cfg = C.load_with_overrides(config, ())
    pots = {"w": vw} if vw is not None else {}
    planes = X.planes_from_config(cfg, angles=angles, potentials=pots)
    return planes, X.faces_from_config(cfg)


def grid(nu, nz, nwires, pitch, angle):
    """Starting grid: u across the wire in pitches, z over one period of the
    U/V crossing pattern along the W wire, m the W wire index."""
    zper = pitch / abs(math.sin(math.radians(angle)))
    u = -0.5 + (np.arange(nu) + 0.5) / nu
    z = (np.arange(nz) + 0.5) / nz * zper
    m = np.arange(nwires)
    return u, z, m, zper


def phases(planes, x, z):
    """Start position relative to each plane's wires, in pitches, in the
    crossed geometry: ``(xi_P - offset_P) / p`` folded to ``[-0.5, 0.5)``."""
    out = {}
    for p in planes:
        a = math.radians(ANGLES.get(p.name, 0.0))
        xi = (x * math.cos(a) - z * math.sin(a) - p.offset) / p.pitch
        out[p.name] = np.mod(xi + 0.5, 1.0) - 0.5
    return out


def _slice_job(args):
    """One phase slice: 2D cell with shifted planes; trace electrons across
    W wire m (all coordinates relative to it)."""
    config, vw, offsets, u, y0, pitch = args
    setup_torch(1)
    from firep import crossed as X
    planes, faces = load_planes(config, vw, {})
    planes = X.aligned(planes, offsets)
    model = X.CrossedField(planes, *faces)
    err = model.fit(n_per=1024, span=10.0)
    start = np.column_stack((u * pitch, np.full(len(u), y0), np.zeros(len(u))))
    land = X.drift(model, start)
    return land.label, land.time, {k: v["rms"] for k, v in err.items()}


def run_random(config, vw, n, nwires=8, y0=100.0, seed=0):
    """Crossed model, electrons at uniformly random (x, z) over ``nwires`` W
    wires and one period along them: unbiased coverage of every plane's
    relative position, for maps against those positions."""
    from firep import crossed as X
    planes, faces = load_planes(config, vw, ANGLES)
    pitch = next(p.pitch for p in planes if p.name == "w")
    zper = pitch / abs(math.sin(math.radians(ANGLES["v"])))
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.5, nwires - 0.5, n) * pitch
    z = rng.uniform(0.0, zper, n)
    model = X.CrossedField(planes, *faces)
    errs = {k: v["rms"] for k, v in model.fit().items()}
    land = X.drift(model, np.column_stack((x, np.full(n, y0), z)))
    ph = phases(planes, x, z)
    return dict(label=land.label[:, None, None], time=land.time[:, None, None],
                x=x, z=z, zper=zper, pitch=pitch, vw=np.nan if vw is None else vw,
                surface_rms=json.dumps(errs), **{f"phase_{k}": v for k, v in ph.items()})


def run_model(config, model_name, vw, nu, nz, nwires, y0=100.0, jobs=32):
    from firep import crossed as X
    planes, faces = load_planes(config, vw, ANGLES)
    pitch = next(p.pitch for p in planes if p.name == "w")
    u, z, m, zper = grid(nu, nz, nwires, pitch, ANGLES["v"])
    U, Z, M = np.meshgrid(u, z, m, indexing="ij")
    X0 = (M + U) * pitch
    lab = np.empty(U.shape, dtype="<U8")
    tim = np.empty(U.shape)
    errs = {}

    if model_name == "crossed":
        model = X.CrossedField(planes, *faces)
        err = model.fit()
        errs = {k: v["rms"] for k, v in err.items()}
        start = np.column_stack((X0.ravel(), np.full(X0.size, y0), Z.ravel()))
        land = X.drift(model, start)
        lab[...] = land.label.reshape(U.shape)
        tim[...] = land.time.reshape(U.shape)
    elif model_name == "aligned":
        model = X.CrossedField(X.aligned(planes), *faces)
        err = model.fit()
        errs = {k: v["rms"] for k, v in err.items()}
        start = np.column_stack((u * pitch, np.full(nu, y0), np.zeros(nu)))
        land = X.drift(model, start)
        lab[...] = land.label[:, None, None]
        tim[...] = land.time[:, None, None]
    elif model_name == "slice":
        tasks, keys = [], []
        for j, zj in enumerate(z):
            for k, mk in enumerate(m):
                off = X.slice_offsets(planes, "w", mk, zj)
                off = {n: float(v) for n, v in off.items()}
                tasks.append((config, vw, off, u, y0, pitch))
                keys.append((j, k))
        rms = []
        with ProcessPoolExecutor(jobs) as ex:
            for (j, k), (l, t, e) in zip(keys, ex.map(_slice_job, tasks)):
                lab[:, j, k] = l
                tim[:, j, k] = t
                rms.append(e)
        errs = {n: float(np.sqrt(np.mean([r[n] ** 2 for r in rms]))) for n in rms[0]}
    else:
        raise SystemExit(f"unknown model {model_name}")

    ph = phases(planes, X0, Z)
    return dict(label=lab, time=tim, u=u, z=z, m=m, zper=zper, pitch=pitch,
                vw=np.nan if vw is None else vw,
                surface_rms=json.dumps(errs),
                **{f"phase_{k}": v for k, v in ph.items()})


def w_fraction(config, model_name, vw, nu, nz, nwires, jobs):
    r = run_model(config, model_name, vw, nu, nz, nwires, jobs=jobs)
    return float(np.mean(r["label"] == "w")), r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("out")
    r.add_argument("--model", required=True, choices=["aligned", "slice", "crossed"])
    r.add_argument("--vw", type=float, default=None, help="W potential [V]; default: config")
    r.add_argument("--nu", type=int, default=192)
    r.add_argument("--nz", type=int, default=24)
    r.add_argument("--nwires", type=int, default=8)
    r.add_argument("--jobs", type=int, default=32)
    r.add_argument("--random", type=int, default=0,
                   help="crossed model only: this many electrons at random (x, z)")
    g = sub.add_parser("gshift", help="aligned 2D model with G shifted across U")
    g.add_argument("config")
    g.add_argument("out")
    g.add_argument("--vw", type=float, action="append", required=True)
    g.add_argument("--n", type=int, default=942)
    g.add_argument("--jobs", type=int, default=4)
    f = sub.add_parser("vfloat")
    f.add_argument("config")
    f.add_argument("out")
    f.add_argument("--model", required=True, choices=["aligned", "slice", "crossed"])
    f.add_argument("--lo", type=float, default=-20.0, help="W collects here [V]")
    f.add_argument("--hi", type=float, default=-300.0, help="W collects nothing here [V]")
    f.add_argument("--tol", type=float, default=0.5)
    f.add_argument("--nu", type=int, default=192)
    f.add_argument("--nz", type=int, default=12)
    f.add_argument("--nwires", type=int, default=8)
    f.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    setup_torch(a.jobs)

    if a.cmd == "run":
        if a.random:
            if a.model != "crossed":
                raise SystemExit("--random is for the crossed model")
            res = run_random(a.config, a.vw, a.random, a.nwires)
        else:
            res = run_model(a.config, a.model, a.vw, a.nu, a.nz, a.nwires, jobs=a.jobs)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.out, **res)
        lab, n = res["label"], res["label"].size
        names, counts = np.unique(lab, return_counts=True)
        print(a.model, a.vw, "  ".join(f"{k} {100 * c / n:.2f}%" for k, c in zip(names, counts)))
        return

    if a.cmd == "gshift":
        from firep import crossed as X
        rows = []
        for vw in a.vw:
            planes, faces = load_planes(a.config, vw, {})
            pitch = next(p.pitch for p in planes if p.name == "w")
            x = (-0.5 + (np.arange(a.n) + 0.5) / a.n) * pitch
            start = np.column_stack((x, np.full(a.n, 100.0), np.zeros(a.n)))
            for frac in (0.0, 0.25, 0.5):
                model = X.CrossedField(X.aligned(planes, {"g": frac * pitch}), *faces)
                model.fit(n_per=1024, span=10.0)
                lab = X.drift(model, start).label
                names, counts = np.unique(lab, return_counts=True)
                rows.append(dict(vw=vw, g_offset=frac,
                                 frac={str(k): float(c) / a.n for k, c in zip(names, counts)}))
                print(rows[-1], flush=True)
        json.dump(rows, open(a.out, "w"), indent=1)
        return

    lo, hi = a.lo, a.hi
    flo, _ = w_fraction(a.config, a.model, lo, a.nu, a.nz, a.nwires, a.jobs)
    fhi, _ = w_fraction(a.config, a.model, hi, a.nu, a.nz, a.nwires, a.jobs)
    if flo == 0.0 or fhi > 0.0:
        raise SystemExit(f"bisect needs W landing at {lo} ({flo}) and not at {hi} ({fhi})")
    steps = []
    while abs(hi - lo) > a.tol:
        mid = 0.5 * (lo + hi)
        fm, _ = w_fraction(a.config, a.model, mid, a.nu, a.nz, a.nwires, a.jobs)
        steps.append([mid, fm])
        print(f"  V_W {mid:8.2f} V: W fraction {fm:.5f}")
        if fm > 0.0:
            lo = mid
        else:
            hi = mid
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(model=a.model, vfloat=hi, bracket=[lo, hi], steps=steps),
              open(a.out, "w"), indent=1)
    print(f"{a.model}: floating equilibrium V_W = {hi:.2f} V")


if __name__ == "__main__":
    main()
