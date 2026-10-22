#!/usr/bin/env python3
"""Does a thin-wire (monopole-only) cell reproduce Garfield's W-plane
charge pattern?

    thinwire.py OUT.json [--images 21] [--device cuda]

Garfield's SBND cell (aligned planes, ground plane 20 mm below W, cathode
plane 204 mm above W at -10 kV) is solved with firep.wires3d twice:

dipole    firep's basis: per wire row a monopole (line charge, psi) and two
          dipoles, and the same for every Bloch mode of a weighting solve.
monopole  the dipole columns dropped: each wire is a line charge whose
          strength is fitted to the wire potentials by least squares, as in
          a thin-wire cell.

Both the drift and the W weighting solve use the variant.  Garfield's six
tracks (x = 0 .. 1.5 mm, 100 mm above W) and their mirror images are
drifted, and the charge on each W wire X is phi_X(end) - phi_X(start) at
the electron's actual end point (no exact-conductor correction: whether the
model has phi = 1 on the collecting wire and 0 on the others there is the
question).  The start term is the single-wire far field (integrals.py) of
the same model, so only the end term differs between variants.
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbnd  # noqa: E402

TRACKS = [0.0, 0.3, 0.6, 0.9, 1.2, 1.5]
KMAX = 10


def monopole_class():
    from firep import wires3d as W

    class Monopole(W.Wires3D):
        """Wires3D with only the monopole columns: psi, and for each Bloch
        mode the real and imaginary parts of psi + R."""

        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.keep = []
            # _plane_cols lays out [psi, X, Y, A_re(M), A_im(M), X_re(M), X_im(M),
            # Y_re(M), Y_im(M)] for M modes: the monopole columns are psi and
            # the A blocks
            for m in self.modes:
                M = len(m)
                self.keep.append([0] + list(range(3, 3 + 2 * M)))
            self.ncols_plane = [len(k) for k in self.keep]
            self.ncols = sum(self.ncols_plane)

        def _plane_cols(self, i, xyz):
            return super()._plane_cols(i, xyz)[:, self.keep[i]]
    return Monopole


def solve(variant, planes, faces, starts, images, device, temperature):
    import torch
    from firep import wires3d as W
    torch.set_default_dtype(torch.float64)
    cls = W.Wires3D if variant == "dipole" else monopole_class()
    p = sbnd.PITCH
    dm = cls.for_problem(planes, faces, W.Problem("drift"), 2.2, 3, device=device)
    derr = dm.fit(n_per=max(3000, 4 * dm.ncols), region=dict(angle=0.0, u=(-30, 30), v=(-30, 30)))
    land = W.drift(dm, starts, temperature=temperature)
    wm = cls.for_problem(planes, faces, W.Problem("weighting", "w", images), 2.2, 3, device=device)
    werr = wm.fit(n_per=max(16000, 4 * wm.ncols), region=dict(angle=0.0, u=(-images * p / 2, images * p / 2), v=(-1, 1)))
    j0, imp = wm.wire_index("w", starts)
    p0 = wm.potential(starts, block=1024)
    p1 = wm.potential(land.end, block=1024)
    offs = np.arange(-KMAX, KMAX + 1)
    cols = np.mod(j0[:, None] + offs[None, :], images)
    pw = next(q for q in planes if q.name == "w")
    h = starts[:, 1] - pw.y
    d = (imp[:, None] - offs[None, :]) * p
    phi_sum = p0.sum(axis=1)
    start1 = (phi_sum[:, None] / np.pi) * (np.arctan((d + p / 2) / h[:, None]) - np.arctan((d - p / 2) / h[:, None]))
    q = np.take_along_axis(p1, cols, axis=1) - start1        # (n, 21): charge on wire at offset k
    return dict(q=q, label=list(land.label), end=land.end.tolist(),
                derr={k: v["rms"] for k, v in derr.items()}, werr={k: v["rms"] for k, v in werr.items()},
                werr_max={k: v["max"] for k, v in werr.items()}, ncols=[dm.ncols, wm.ncols])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--images", type=int, default=21)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    gf = sbnd.RUNS["gfgeom"]
    planes, faces = sbnd.planes_and_faces(replace(gf, delta=0.0), angles={k: 0.0 for k in sbnd.PLANES})
    xs = np.array(TRACKS + [-x for x in TRACKS[1:]])
    starts = np.column_stack((np.where(xs == 0, 1e-3, xs), np.full(len(xs), sbnd.RESPONSE_PLANE), np.zeros(len(xs))))
    res = dict(tracks=xs.tolist(), images=a.images, kmax=KMAX, variants={})
    for var in ("dipole", "monopole"):
        r = solve(var, planes, faces, starts, a.images, a.device, gf.temperature)
        res["variants"][var] = dict(
            charge={f"{x:+.2f}": {f"{3.0 * k:+.1f}": float(r["q"][i, k + KMAX]) for k in range(-KMAX, KMAX + 1)}
                    for i, x in enumerate(xs)},
            label=r["label"], derr=r["derr"], werr=r["werr"], werr_max=r["werr_max"], ncols=r["ncols"])
        print(f"== {var}: columns {r['ncols']}, drift surface rms {r['derr']}, W weighting surface rms {r['werr']} max {r['werr_max']}")
        for i, x in enumerate(xs):
            qq = r["q"][i]
            left, right = qq[:KMAX].sum(), qq[KMAX + 1:].sum()
            print(f"  x {x:+.1f} -> {r['label'][i]}:  Q(-3) {qq[KMAX - 1]:+.5f}  Q(0) {qq[KMAX]:+.5f}  "
                  f"Q(+3) {qq[KMAX + 1]:+.5f}   left {left:+.5f}  right {right:+.5f}  total {qq.sum():+.5f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
