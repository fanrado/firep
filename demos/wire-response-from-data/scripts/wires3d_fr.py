#!/usr/bin/env python3
"""Field responses of crossed wire planes: full 3D, and phase slices cut
perpendicular to any one plane, computed by the same code (firep.wires3d).

    wires3d_fr.py crossed CONFIG OUT.npz [--vw V] [--n 6000]
    wires3d_fr.py slices  CONFIG OUT.npz --across {u,v,w} [--vw V] [--nslices 64]

Both modes: a drift solve, one weighting solve per plane (16-wire Bloch
supercell: wires m + 16 j share a right-hand side), electrons from y = 100 mm,
Shockley-Ramo charge Q_j(t) = phi_j(r(t)) along each path, current by
differencing on a 0.1 us grid.  Every plane's response is indexed by the
electron's start relative to that plane's nearest wire (offset 0), binned in
impact, and averaged.

crossed
    U and V at their stereo angles; electrons at random (x, z) over a patch
    of the anode; averaging over the patch is averaging along every wire
    direction at once.
slices
    2D cells perpendicular to the plane ``--across``: the other planes at
    angle zero, shifted to where their wires sit at distance t along wire m of
    that plane.  Averaging over slices is averaging along that plane's wires.
"""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ANGLES = {"u": -35.707, "v": 35.707}
PLANES = ["u", "v", "w"]
IMAGES = 16
KMAX = 7                       # wire offsets -KMAX..KMAX
NBINS = 20
TICK = 0.1
TMAX = 120.0
KCUT, ORDER = 2.2, 3


def torch_setup(device, threads=None):
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_default_dtype(torch.float64)
    if threads:
        torch.set_num_threads(threads)
    return torch


def load(config, vw, angles):
    from firep import config as C, crossed as X
    cfg = C.load_with_overrides(config, ())
    planes = X.planes_from_config(cfg, angles=angles, potentials={} if vw is None else {"w": vw})
    return planes, X.faces_from_config(cfg)


class Accumulator:
    """Per plane: current (k, impact bin, time), net charge, counts, landing."""

    LABELS = ["u", "v", "w", "mesh", "g", "cathode", "stalled"]

    def __init__(self):
        nk, nt = 2 * KMAX + 1, int(round(TMAX / TICK))
        self.cur = np.zeros((3, nk, NBINS, nt))
        self.chg = np.zeros((3, nk, NBINS))
        self.cnt = np.zeros((3, NBINS))
        self.land = np.zeros((3, NBINS, len(self.LABELS)))
        self.edges = np.linspace(-0.5, 0.5, NBINS + 1)
        self.grid = np.arange(nt + 1) * TICK

    def add(self, ip, impact, label, t, Q):
        """One electron on plane ip: impact in pitches, its path times t (n,)
        and charges Q (n, 2 KMAX + 1) on wires at offsets -KMAX..KMAX."""
        b = int(np.clip(np.digitize(impact, self.edges) - 1, 0, NBINS - 1))
        for kk in range(Q.shape[1]):
            qi = np.interp(self.grid, t, Q[:, kk], left=Q[0, kk], right=Q[-1, kk])
            self.cur[ip, kk, b] += np.diff(qi) / TICK
            self.chg[ip, kk, b] += Q[-1, kk] - Q[0, kk]
        self.cnt[ip, b] += 1
        if label in self.LABELS:
            self.land[ip, b, self.LABELS.index(label)] += 1

    def merge(self, o):
        self.cur += o.cur
        self.chg += o.chg
        self.cnt += o.cnt
        self.land += o.land

    def result(self, **meta):
        n = np.maximum(self.cnt, 1)
        return dict(current=self.cur / n[:, None, :, None], charge=self.chg / n[:, None, :],
                    count=self.cnt, landed=self.land / n[:, :, None],
                    labels=np.array(self.LABELS), planes=np.array(PLANES),
                    offsets=np.arange(-KMAX, KMAX + 1), bins=self.edges,
                    time=(np.arange(len(self.grid) - 1) + 0.5) * TICK, **meta)


def responses(planes, faces, starts, region_for, device, acc, report=None):
    """Drift, three weighting solves, Ramo charge along every path."""
    from firep import wires3d as W
    import torch
    dm = W.Wires3D.for_problem(planes, faces, W.Problem("drift"), KCUT, ORDER, device=device)
    derr = dm.fit(n_per=max(3000, dm.ncols), region=region_for(None))
    land = W.drift(dm, starts, store_every=1)
    errs = {"drift": derr}
    for ip, name in enumerate(PLANES):
        wm = W.Wires3D.for_problem(planes, faces, W.Problem("weighting", name, IMAGES),
                                   KCUT, ORDER, device=device)
        errs[name] = wm.fit(n_per=max(16000, int(2 * wm.ncols)), region=region_for(name))
        j0, imp = wm.wire_index(name, starts)
        lens = [len(pth) for pth in land.paths]
        allp = np.vstack([pth[:, :3] for pth in land.paths])
        phi = wm.potential(allp, block=1024)                      # (npts, IMAGES)
        jall, _ = wm.wire_index(name, allp)
        s = 0
        for e, L in enumerate(lens):
            ph = phi[s:s + L]
            t = land.paths[e][:, 3]
            cols = np.mod(j0[e] + np.arange(-KMAX, KMAX + 1), IMAGES)
            acc.add(ip, imp[e], land.label[e], t, ph[:, cols])
            s += L
        if report:
            report(f"  {name}: {wm.describe()}, surface rms "
                   + ", ".join(f"{k} {1e3 * v['rms']:.3f}" for k, v in errs[name].items()) + " mV")
        del wm
        if device != "cpu":
            torch.cuda.empty_cache()
    return land, errs


def run_crossed(a):
    torch_setup(a.device)
    planes, faces = load(a.config, a.vw, ANGLES)
    p = next(q.pitch for q in planes if q.name == "w")
    rng = np.random.default_rng(a.seed)
    x = rng.uniform(-a.half_x, a.half_x, a.n)
    z = rng.uniform(-a.half_z, a.half_z, a.n)
    starts = np.column_stack((x, np.full(a.n, 100.0), z))
    reg = {None: dict(angle=0.0, u=(-40, 40), v=(-40, 40))}
    for name in PLANES:
        ang = ANGLES.get(name, 0.0)
        # two supercells across and 150 mm along: the fit must resolve every
        # modulation the basis keeps (firep.wires3d.plane_modes, resolution)
        reg[name] = dict(angle=ang, u=(-IMAGES * p, IMAGES * p), v=(-75, 75))
    acc = Accumulator()
    land, errs = responses(planes, faces, starts, lambda n: reg[n], a.device, acc, report=print)
    names, counts = np.unique(land.label, return_counts=True)
    print("landing", {k: round(100 * c / a.n, 2) for k, c in zip(names, counts)})
    return acc.result(model="crossed", vw=np.nan if a.vw is None else a.vw,
                      errors=json.dumps(errs))


def _slice_job(args):
    config, vw, across, m, t, nimp, device = args
    torch_setup(device, 2)
    from firep import crossed as X
    planes, faces = load(config, vw, ANGLES)
    ref = next(q for q in planes if q.name == across)
    # rotate so the reference plane is at angle zero, then shift the others
    rot = [X.replace(q, angle=q.angle - ref.angle) for q in planes]
    off = X.slice_offsets(rot, across, m, t)
    sl = X.aligned(rot, {k: float(v) for k, v in off.items()})
    p = ref.pitch
    u = -0.5 + (np.arange(nimp) + 0.5) / nimp
    starts = np.column_stack((u * p, np.full(nimp, 100.0), np.zeros(nimp)))
    reg = dict(angle=0.0, u=(-IMAGES * p / 2, IMAGES * p / 2), v=(-1, 1))
    acc = Accumulator()
    land, errs = responses(sl, faces, starts, lambda n: reg, device, acc)
    worst = max(v["rms"] for e in errs.values() for v in e.values())
    return acc, worst, list(land.label)


def run_slices(a):
    across = a.across
    planes, _ = load(a.config, a.vw, ANGLES)
    ref = next(q for q in planes if q.name == across)
    others = [q for q in planes if abs(q.angle - ref.angle) > 1e-9]
    # length along the reference wire over which the crossing pattern is sampled
    period = max(q.pitch / abs(math.sin(math.radians(q.angle - ref.angle))) for q in others)
    length = period if across == "w" else 8 * ref.pitch / abs(math.sin(math.radians(ANGLES["v"])))
    gold = (math.sqrt(5) - 1) / 2
    tasks = []
    for j in range(a.nslices):
        m = j % a.nwires
        t = ((j + 0.5) * gold % 1.0) * length
        if a.aligned:                       # the 2D model: no shifts at all
            m, t = 0, 0.0
        tasks.append((a.config, a.vw, across, m, t, a.impacts, "cpu"))
    acc = Accumulator()
    worst = 0.0
    with ProcessPoolExecutor(a.jobs) as ex:
        for (cfg, vw, ac, m, t, ni, dev), (r, w, lab) in zip(tasks, ex.map(_slice_job, tasks)):
            acc.merge(r)
            worst = max(worst, w)
            print(f"slice across {ac}: wire {m}, t {t:6.2f} mm, worst surface rms "
                  f"{1e3 * w:.3f} mV", flush=True)
    return acc.result(model="aligned" if a.aligned else f"slices-{across}", vw=np.nan if a.vw is None else a.vw,
                      worst_surface_rms=worst, length=length)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crossed")
    s = sub.add_parser("slices")
    for q in (c, s):
        q.add_argument("config")
        q.add_argument("out")
        q.add_argument("--vw", type=float, default=None)
    c.add_argument("--n", type=int, default=6000)
    c.add_argument("--half-x", type=float, default=18.84)
    c.add_argument("--half-z", type=float, default=16.0)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--device", default="cuda")
    s.add_argument("--across", required=True, choices=PLANES)
    s.add_argument("--nslices", type=int, default=64)
    s.add_argument("--nwires", type=int, default=8)
    s.add_argument("--impacts", type=int, default=41)
    s.add_argument("--jobs", type=int, default=32)
    s.add_argument("--aligned", action="store_true",
                   help="one unshifted slice: the aligned 2D model, same code")
    a = ap.parse_args()
    res = run_crossed(a) if a.cmd == "crossed" else run_slices(a)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **res)


if __name__ == "__main__":
    main()
