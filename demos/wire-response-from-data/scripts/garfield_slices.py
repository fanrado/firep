#!/usr/bin/env python3
"""Garfield phase slices: the 2D cell with U and V shifted, averaged along W.

    garfield_slices.py OUT.npz [--vw V] [--grid 8] [--step 0.02] [--jobs 48]

Along W wire m at height z, the crossed U and V wires (+-35.7 deg) sit at
offsets delta_U, delta_V across the pitch relative to that W wire
(firep.crossed.slice_offsets; quasi3d note).  Over many W wires and the full
wire length these offsets fill the torus [0, p)^2 uniformly, so the average
along W is the average over a regular ``grid`` x ``grid`` set of (delta_U,
delta_V) slices.  G stays aligned with W, as in the quasi3d note.

Each slice is a Garfield run (garfield_run.run_table) with one electron per
impact across the full W pitch (-p/2..p/2, ``step``).  Each plane's
responses are binned by the impact relative to that plane's own (shifted)
wires, with wire labels moved to the nearest wire, and averaged over slices.
The mirror image (x, o) -> (-x, -o) of the slice average is averaged in too,
and the table is written for 0..p/2 in the garfield_run.py layout, so the
helpers in garfield_tools apply unchanged.  ``count`` holds the number of
(slice, impact) samples in each bin per plane.
"""
import argparse
import json

import numpy as np

import garfield_run as GR

PITCH = GR.PITCH


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--vw", type=float, default=0.0)
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--step", type=float, default=0.02, help="impact step [mm]")
    ap.add_argument("--jobs", type=int, default=48)
    a = ap.parse_args()

    p = PITCH
    nh = int(round(p / 2 / a.step))
    step = p / 2 / nh
    full = np.round(np.arange(-nh, nh) * step, 6)          # -p/2 .. p/2 - step
    half = np.round(np.arange(nh + 1) * step, 6)           # 0 .. p/2
    acc = cnt = None
    deltas = (np.arange(a.grid) + 0.5) / a.grid * p - p / 2
    slices = [(du, dv) for du in deltas for dv in deltas]
    for i, (du, dv) in enumerate(slices):
        tab = GR.run_table(full, a.vw, {"u": du, "v": dv}, jobs=a.jobs)
        cur, t = tab["current"], tab["time"]
        nw = cur.shape[1]
        off = np.arange(nw) - nw // 2
        if acc is None:
            acc = np.zeros((3, nw, 2 * nh, len(t)))
            cnt = np.zeros((3, 2 * nh))
        for j, d in enumerate((du, dv, 0.0)):
            r = full - d
            n = np.floor(r / p + 0.5).astype(int)
            rel = r - n * p
            b = np.clip(np.round(rel / step).astype(int) + nh, 0, 2 * nh - 1)
            for k in range(len(full)):
                for io, o in enumerate(off):
                    jo = o - n[k]
                    if -(nw // 2) <= jo <= nw // 2:
                        acc[j, jo + nw // 2, b[k]] += cur[j, io, k]
                cnt[j, b[k]] += 1
        print(f"slice {i + 1}/{len(slices)}: dU {du:+.3f} dV {dv:+.3f} mm", flush=True)
    avg = acc / np.maximum(cnt, 1)[:, None, :, None]
    # mirror: (x, o) -> (-x, -o); bins are at full[k], mirror bin of k is 2nh - k
    sym = np.zeros((3, acc.shape[1], nh + 1, acc.shape[-1]))
    for k, x in enumerate(half):
        kp = nh + k if k < nh else None                    # +x bin
        km = nh - k                                        # -x bin
        parts = []
        if kp is not None:
            parts.append(avg[:, :, kp])
        if 0 <= km < 2 * nh:
            parts.append(avg[:, ::-1, km])
        sym[:, :, k] = np.mean(parts, axis=0)
    params = dict(vw=a.vw, grid=a.grid, step=step, slices=[list(s) for s in slices],
                  model="garfield phase slices, averaged along W", pitch=p)
    np.savez_compressed(a.out, current=sym, time=t, impact=half, count=cnt,
                        wire_x=tab["wire_x"], cell=tab["cell"], params=json.dumps(params))
    q = sym.sum(-1) * (t[1] - t[0]) * 0.49549801
    print(f"{a.out}: net charge on the nearest wire (x NORM), by impact 0..p/2:")
    for j, pl in enumerate("UVW"):
        print(f"  {pl}: " + " ".join(f"{v:+.2f}" for v in q[j, sym.shape[1] // 2, ::max(1, nh // 10)]))


if __name__ == "__main__":
    main()
