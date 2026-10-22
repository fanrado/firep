#!/usr/bin/env python3
"""Total charge each path induces on the wires of each plane: the time
integral of the field-response current, for every geometry model.

    integrals.py OUT.json [--run nominal] [--n 3000] [--nslices 32]
                          [--images 21] [--device cuda]

For an electron starting at r0 and ending at r1, the charge induced on wire
k is int I_k dt = phi_k(r1) - phi_k(r0), with phi_k the weighting potential
of wire k (+1 for an electron collected on k, 0 for one that passes).  The
start is 100 mm above W, as in Wire-Cell's responses.

For each plane P and model, wire 0 of P and electrons at random start
positions: an electron whose nearest P wire is wire m contributes the charge
on wire 0, i.e. on offset -m from its own wire.  "central" pools electrons
in wire 0's own region (m = 0), "side" those in the regions of wires
m = +-1..+-10 (Wire-Cell's +-10-wire window).  Reported per region: the
mean, and the value of largest magnitude (signed); also the mean against the
wire offset.

firep models use firep.wires3d with a Bloch supercell of ``--images`` wires
per weighting solve (21: offsets -10..10).  The end value phi_k(r1) is
exact: the electron ends on a wire surface, where phi_k is 1 or 0.  The
start value at 100 mm is the far field.  In a periodic supercell it is
Phi_P(y0)/N on every wire (Phi_P the plane-summed potential), an artefact
that scales as 1/N and never converges to a single wire's value; larger
supercells (N >= 81) also make the weighting fit fail.  We therefore use
the single-wire far field: Phi_P(y0), exact from the supercell, carried by
one wire's strip of width p at the bottom of a half space,
phi_k = (Phi_P/pi)[atan((d+p/2)/h) - atan((d-p/2)/h)], valid for
p << h << H (h = 100 mm above the plane, H = 2016 mm to the cathode).  The
raw supercell numbers are kept as ``raw_supercell``.  Garfield: integrals of the stored path currents of the
run's response file (six impacts per half pitch, trapezoid-weighted mean).
"""
import argparse
import bz2
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward as F  # noqa: E402
import sbnd  # noqa: E402

PLANES = ["u", "v", "w"]
KMAX = 10


def solve_and_integrate(planes, faces, starts, images, region_w, device, temperature, acc):
    """Drift, weighting per plane, phi(end) - phi(start) on offsets -KMAX..KMAX."""
    import torch
    from firep import wires3d as W
    torch.set_default_dtype(torch.float64)
    dm = W.Wires3D.for_problem(planes, faces, W.Problem("drift"), 2.2, 3, device=device)
    dm.fit(n_per=max(3000, dm.ncols), region=dict(angle=0.0, u=(-30, 30), v=(-30, 30)))
    land = W.drift(dm, starts, temperature=temperature)
    ends = land.end
    for name in PLANES:
        wm = W.Wires3D.for_problem(planes, faces, W.Problem("weighting", name, images), 2.2, 3, device=device)
        wm.fit(n_per=max(16000, int(2 * wm.ncols)), region=region_w(name))
        j0, imp = wm.wire_index(name, starts)
        p0 = wm.potential(starts, block=1024)          # (n, images)
        p1 = wm.potential(ends, block=1024)
        # the tracer stops ~1 um short of the surface; an electron that lands
        # on a conductor takes that conductor's exact weighting value: 1 on
        # the wire of this plane it landed on, 0 on every other conductor
        lab = np.asarray(land.label)
        on_wire = np.isin(lab, PLANES)
        p1[on_wire] = 0.0
        here = lab == name
        if here.any():
            je, _ = wm.wire_index(name, ends[here])
            rows = np.flatnonzero(here)
            p1[rows, np.mod(je, images)] = 1.0
        offs = np.arange(-KMAX, KMAX + 1)
        cols = np.mod(j0[:, None] + offs[None, :], images)
        # raw supercell result: periodic images put Phi_P(y0)/N on every wire
        dq_raw = np.take_along_axis(p1 - p0, cols, axis=1)
        # single-wire start potential: the plane-summed potential at the start
        # (exact from the supercell) spread by a strip of width p on the plane,
        # (Phi/pi)[atan((d+p/2)/h) - atan((d-p/2)/h)], h the height above P
        pl = next(q for q in planes if q.name == name)
        phi_sum = p0.sum(axis=1)                        # Phi_P at each start
        h = starts[:, 1] - pl.y
        d = (imp[:, None] - offs[None, :]) * pl.pitch   # electron minus wire, across P's wires
        start1 = (phi_sum[:, None] / np.pi) * (np.arctan((d + pl.pitch / 2) / h[:, None])
                                               - np.arctan((d - pl.pitch / 2) / h[:, None]))
        dq = np.take_along_axis(p1, cols, axis=1) - start1   # end value is exact (0 or 1 on a wire)
        acc[name].append(dq)
        acc.setdefault(name + "_raw", []).append(dq_raw)
        acc.setdefault(name + "_phisum", []).append(phi_sum)
        del wm
        if device != "cpu":
            torch.cuda.empty_cache()
    return land


def summarise(dq):
    """dq: (n, 2K+1) charge on own-wire offset k.  Wire 0 seen from an electron
    in region m is offset k = -m: central is k = 0, side is k != 0."""
    k0 = KMAX
    cen = dq[:, k0]
    side = np.delete(dq, k0, axis=1).ravel()
    big = lambda a: float(a[np.argmax(np.abs(a))])
    return dict(central_mean=float(cen.mean()), central_max=big(cen),
                side_mean=float(side.mean()), side_max=big(side),
                mean_by_region=[float(x) for x in dq.mean(axis=0)[::-1]],     # index m = -K..K
                maxabs_by_region=[big(dq[:, i]) for i in range(dq.shape[1])][::-1])


def pack(acc):
    out = {}
    for k in PLANES:
        out[k] = summarise(np.vstack(acc[k]))
        out[k]["raw_supercell"] = summarise(np.vstack(acc[k + "_raw"]))
        out[k]["phi_sum_start"] = float(np.concatenate(acc[k + "_phisum"]).mean())
    return out


def garfield(spec):
    """Integrals of a Wire-Cell response file's paths, collected electron = +1."""
    d = json.load(bz2.open(F.GARFIELD if spec == "garfield" else spec))["FieldResponse"]
    period = float(d["period"])
    out = {}
    for ip, name in enumerate(PLANES):
        pl = d["planes"][ip]["PlaneResponse"]
        pitch = float(pl["pitch"])
        q, pos = [], []
        for p in pl["paths"]:
            pp = float(p["PathResponse"]["pitchpos"])
            q.append(-np.sum(p["PathResponse"]["current"]["array"]["elements"]) * period)
            pos.append(pp)
        q, pos = np.array(q), np.array(pos)
        o = np.argsort(pos)
        q, pos = q[o], pos[o]
        # paths come in groups of six spanning half a pitch from a wire (the
        # wire is the group's position that is a multiple of the pitch); the
        # group, not rounding, says which wire's region a path belongs to
        region = np.zeros(len(q), dtype=int)
        for g in range(len(q) // 6):
            gp = pos[6 * g:6 * g + 6]
            wire = gp[np.argmin(np.abs(gp / pitch - np.round(gp / pitch)))]
            region[6 * g:6 * g + 6] = int(round(wire / pitch))
        w = np.tile([0.5, 1, 1, 1, 1, 0.5], len(q) // 6)
        mean_r, max_r = {}, {}
        for m in range(-KMAX, KMAX + 1):
            sel = region == m
            if sel.any():
                mean_r[m] = float(np.sum(w[sel] * q[sel]) / np.sum(w[sel]))
                max_r[m] = float(q[sel][np.argmax(np.abs(q[sel]))])
        side_keys = [m for m in mean_r if m != 0]
        side_vals = np.concatenate([q[region == m] for m in side_keys])
        out[name] = dict(central_mean=mean_r[0], central_max=max_r[0],
                         side_mean=float(np.mean([mean_r[m] for m in side_keys])),
                         side_max=float(side_vals[np.argmax(np.abs(side_vals))]),
                         mean_by_region=[mean_r.get(m, float("nan")) for m in range(-KMAX, KMAX + 1)],
                         maxabs_by_region=[max_r.get(m, float("nan")) for m in range(-KMAX, KMAX + 1)])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--run", default="nominal")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--nslices", type=int, default=32)
    ap.add_argument("--images", type=int, default=21)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--garfield", default="garfield")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default="aligned,slices,full3d,garfield")
    a = ap.parse_args()
    models = a.models.split(",")
    from firep import crossed as X
    run = sbnd.RUNS[a.run]
    rng = np.random.default_rng(a.seed)
    p, P, y0, N = sbnd.PITCH, sbnd.PERIOD, sbnd.RESPONSE_PLANE, a.images
    res = dict(run=a.run, n=a.n, images=N, kmax=KMAX, models={})

    def reg2d(name):
        return dict(angle=0.0, u=(-N * p / 2, N * p / 2), v=(-1, 1))

    def reg3d(name):
        return dict(angle=sbnd.ANGLES[name], u=(-N * p, N * p), v=(-75, 75))

    # aligned 2D
    acc = {k: [] for k in PLANES}
    if "aligned" not in models:
        acc = None
    planes, faces = sbnd.planes_and_faces(replace(run, delta=0.0), angles={k: 0.0 for k in PLANES})
    st = np.column_stack((rng.uniform(-0.5, 0.5, a.n) * p, np.full(a.n, y0), np.zeros(a.n)))
    if acc is not None:
        solve_and_integrate(planes, faces, st, N, reg2d, a.device, run.temperature, acc)
        res["models"]["aligned"] = pack(acc)
        print("aligned done", flush=True)
    planes, faces = sbnd.planes_and_faces(run)
    if "slices" in models:
        acc = {k: [] for k in PLANES}
        m = max(a.n // a.nslices, 20)
        for j in range(a.nslices):
            z = (j + rng.uniform()) / a.nslices * P
            off = X.slice_offsets(planes, "w", 0, z)
            sl = X.aligned(planes, {kk: float(v) for kk, v in off.items()})
            st = np.column_stack((rng.uniform(-0.5, 0.5, m) * p, np.full(m, y0), np.zeros(m)))
            solve_and_integrate(sl, faces, st, N, reg2d, a.device, run.temperature, acc)
        res["models"]["slices"] = pack(acc)
        print("slices done", flush=True)
    if "full3d" in models:
        acc = {k: [] for k in PLANES}
        st = np.column_stack((rng.uniform(-0.5, 0.5, a.n) * p, np.full(a.n, y0), rng.uniform(0, P, a.n)))
        solve_and_integrate(planes, faces, st, N, reg3d, a.device, run.temperature, acc)
        res["models"]["full3d"] = pack(acc)
        print("full3d done", flush=True)
    if "garfield" in models:
        res["models"]["garfield"] = garfield(a.garfield)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for mname, d in res["models"].items():
        for pl in PLANES:
            s = d[pl]
            print(f"{mname:8s} {pl}: central mean {s['central_mean']:+.4f} max {s['central_max']:+.4f}   "
                  f"side mean {s['side_mean']:+.5f} max {s['side_max']:+.4f}")


if __name__ == "__main__":
    main()
