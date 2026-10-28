#!/usr/bin/env python3
"""Per-electron collection responses of SBND's wire planes in three
geometry models, kept unaveraged so diffusion can be folded in later.

    fr.py MODEL OUT.npz [--run SPEC] [--nu 100] [--nz 32] [--device cuda]
                        [--basis full|thin]

MODEL is one of

aligned
    U, V and Y wires parallel and stacked (offsets 0): one 2D cell.
slices
    phase slices across the Y wires: 2D cells with U and V shifted to where
    their wires cross Y wire 0 at height z (``--nz`` heights over one U/V
    crossing period p / sin 60 = 3.464 mm).
full3d
    U and V at -+60 deg (firep.wires3d), electrons on a grid over one Y
    pitch and one crossing period.

All three use firep.wires3d (analytic B_c, no network) between the mesh and
the real cathode (2016 mm), so the drift field and the weighting far field
are the detector's.  Electrons start at y = 100 mm (Wire-Cell's response
plane), on a grid u (``--nu`` points across one pitch, in pitches from the
Y wire they start nearest) x z.  For each electron the Shockley-Ramo charge
on collection wires at offsets -8..7 from its nearest wire (one 16-wire
Bloch supercell: their sum is the whole plane's), and its height and field
magnitude, are saved on a 0.1 us grid.  Lattice symmetry: an electron at
(x + p, z + P/2) is equivalent to one at (x, z) with every wire offset
shifted by one (P the crossing period), which forward.py uses to build the
response to a track crossing many wires.

``--basis thin`` drops the dipole columns from both solves, so that each wire
is a line charge (thinwire.py): a thin-wire cell like Garfield's.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbnd  # noqa: E402

IMAGES = 16
KOFF = np.arange(-IMAGES // 2, IMAGES // 2)      # -8..7
TICK = 0.1
TMAX = 120.0                     # us: covers the transit from 100 mm down to ~250 V/cm
KCUT, ORDER = 2.2, 3


def torch_setup(device):
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_default_dtype(torch.float64)
    return torch


def retime(dm, land, speed):
    """Recompute each path's times with another speed law (paths depend only
    on the field direction, not the speed)."""
    for k, pth in enumerate(land.paths):
        e = np.linalg.norm(dm.efield(pth[:, :3]), axis=1)
        v = np.maximum(speed(e), 1e-6)
        ds = np.linalg.norm(np.diff(pth[:, :3], axis=0), axis=1)
        pth[:, 3] = np.r_[0.0, np.cumsum(ds / (0.5 * (v[1:] + v[:-1])))]
        land.time[k] = pth[-1, 3]


def solve(planes, faces, starts, reg_drift, reg_weight, device, temperature, log, speed=None,
          cls=None):
    """Drift and Y weighting solves; per-electron Q (n, 16, nt), y(t), E(t).
    ``cls`` replaces firep.wires3d.Wires3D (e.g. thinwire's monopole basis)."""
    from firep import wires3d as W
    cls = cls or W.Wires3D
    nt = int(round(TMAX / TICK))
    grid = np.arange(nt + 1) * TICK
    dm = cls.for_problem(planes, faces, W.Problem("drift"), KCUT, ORDER, device=device)
    derr = dm.fit(n_per=max(3000, dm.ncols), region=reg_drift)
    land = W.drift(dm, starts, store_every=1, temperature=temperature)
    if speed is not None:
        retime(dm, land, speed)
    wm = cls.for_problem(planes, faces, W.Problem("weighting", "w", IMAGES),
                               KCUT, ORDER, device=device)
    werr = wm.fit(n_per=max(16000, int(2 * wm.ncols)), region=reg_weight)
    log(f"  drift {dm.describe()}: " + ", ".join(f"{k} {1e3 * v['rms']:.2f}" for k, v in derr.items())
        + f" mV;  weighting {wm.describe()}: "
        + ", ".join(f"{k} {1e6 * v['rms']:.2f}" for k, v in werr.items()) + " uV")
    j0, imp = wm.wire_index("w", starts)
    lens = [len(p) for p in land.paths]
    allp = np.vstack([p[:, :3] for p in land.paths])
    phi = wm.potential(allp, block=2048)                        # (npts, IMAGES)
    emag = np.linalg.norm(dm.efield(allp), axis=1)
    n = len(starts)
    Q = np.zeros((n, IMAGES, nt + 1), dtype=np.float32)
    Y = np.zeros((n, nt + 1), dtype=np.float32)
    E = np.zeros((n, nt + 1), dtype=np.float32)
    s = 0
    for e, L in enumerate(lens):
        t = land.paths[e][:, 3]
        ph, yy, ee = phi[s:s + L], allp[s:s + L, 1], emag[s:s + L]
        cols = np.mod(j0[e] + KOFF, IMAGES)
        for i, c in enumerate(cols):
            Q[e, i] = np.interp(grid, t, ph[:, c])
        Y[e] = np.interp(grid, t, yy)
        E[e] = np.interp(grid, t, ee, right=np.nan)
        s += L
    errs = {"drift": derr, "weighting": werr}
    return dict(Q=Q, y=Y, emag=E, impact=imp, label=land.label.astype(str),
                tland=land.time, errors=json.dumps(errs))


def grid_u(nu):
    return -0.5 + (np.arange(nu) + 0.5) / nu


def run_full3d(a, run):
    planes, faces = sbnd.planes_and_faces(run)
    p = sbnd.PITCH
    u = grid_u(a.nu)
    z = (np.arange(a.nz) + 0.5) / a.nz * sbnd.PERIOD
    U, Z = np.meshgrid(u, z, indexing="ij")
    starts = np.column_stack((U.ravel() * p, np.full(U.size, sbnd.RESPONSE_PLANE), Z.ravel()))
    regd = dict(angle=0.0, u=(-30, 30), v=(-30, 30))
    regw = dict(angle=0.0, u=(-IMAGES * p, IMAGES * p), v=(-75, 75))
    out = solve(planes, faces, starts, regd, regw, a.device, run.temperature, print, a.speedfn, a.cls)
    out.update(u=u, z=z, shape=np.array([a.nu, a.nz]))
    return out


def run_slices(a, run, aligned=False):
    from firep import crossed as X
    planes, faces = sbnd.planes_and_faces(run)
    p = sbnd.PITCH
    u = grid_u(a.nu)
    z = np.zeros(1) if aligned else (np.arange(a.nz) + 0.5) / a.nz * sbnd.PERIOD
    parts = []
    for zz in z:
        off = {k: 0.0 for k in sbnd.PLANES} if aligned else X.slice_offsets(planes, "w", 0, zz)
        sl = X.aligned(planes, {k: float(v) for k, v in off.items()})
        starts = np.column_stack((u * p, np.full(len(u), sbnd.RESPONSE_PLANE), np.zeros(len(u))))
        regd = dict(angle=0.0, u=(-2 * p, 2 * p), v=(-1, 1))
        regw = dict(angle=0.0, u=(-IMAGES * p / 2, IMAGES * p / 2), v=(-1, 1))
        print(f"slice z = {zz:.3f} mm, offsets "
              + ", ".join(f"{k} {float(v):+.3f}" for k, v in off.items()), flush=True)
        parts.append(solve(sl, faces, starts, regd, regw, a.device, run.temperature, print,
                           a.speedfn, a.cls))
    out = {k: np.concatenate([q[k] for q in parts]) for k in ("Q", "y", "emag", "impact",
                                                              "label", "tland")}
    # (nu, nz) ordering to match full3d: parts are z-major
    for k in ("Q", "y", "emag", "impact", "label", "tland"):
        v = out[k].reshape((len(z), len(u)) + out[k].shape[1:])
        out[k] = np.swapaxes(v, 0, 1).reshape((len(u) * len(z),) + out[k].shape[1:])
    out.update(u=u, z=z, shape=np.array([len(u), len(z)]),
               errors=json.dumps([json.loads(q["errors"]) for q in parts]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", choices=["aligned", "slices", "full3d"])
    ap.add_argument("out")
    ap.add_argument("--run", default="nominal")
    ap.add_argument("--nu", type=int, default=100)
    ap.add_argument("--nz", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--speed", default=None,
                    help="walkowiak (at the run temperature) or table:NAME (Garfield e/p table); "
                         "default: the run's speed law")
    ap.add_argument("--basis", choices=["full", "thin"], default="full",
                    help="thin: monopoles only (no dipole columns), a thin-wire cell")
    a = ap.parse_args()
    torch_setup(a.device)
    run = sbnd.run_from_spec(a.run)
    a.speed = a.speed or run.speed
    a.cls = None
    if a.basis == "thin":
        import thinwire
        a.cls = thinwire.monopole_class()
    a.speedfn = None if a.speed == "walkowiak" else sbnd.speed_function(a.speed, run.temperature)
    t0 = time.time()
    res = run_full3d(a, run) if a.model == "full3d" else run_slices(a, run, a.model == "aligned")
    lab, cnt = np.unique(res["label"], return_counts=True)
    landing = {k: float(c) / len(res["label"]) for k, c in zip(lab, cnt)}
    q = res["Q"]
    ramo = (q[:, :, -1] - q[:, :, 0]).sum(axis=1)
    meta = dict(model=a.model, run=run.name, cathode=run.cathode, bias=run.bias, delta=run.delta,
                mesh_gap=run.mesh_gap, length=run.length, speed=a.speed, basis=a.basis,
                temperature=run.temperature, tick=TICK,
                koff=KOFF.tolist(), landing=landing, seconds=time.time() - t0,
                ramo_w_mean=float(ramo[res["label"] == "w"].mean()))
    print(json.dumps(meta))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, meta=json.dumps(meta), koff=KOFF,
                        time=np.arange(q.shape[-1]) * TICK, **res)


if __name__ == "__main__":
    main()
