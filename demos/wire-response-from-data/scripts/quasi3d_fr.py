#!/usr/bin/env python3
"""Field responses of the phase-slice model, averaged along the W wire.

    quasi3d_fr.py DRIFT.yaml WEIGHT.yaml OUT.npz [--vw V] [--nwires 8 --nz 8]
                  [--impacts 41] [--bins 20] [--jobs 16]

Each slice ``(m, z)`` is a 2D cell with the U and V lattices shifted to where
the real U and V wires sit at height ``z`` along W wire ``m``
(``firep.crossed.slice_offsets``).  For each slice: firep's analytic drift
solve and three 21-wire weighting solves with the same shifts, then
``firep.response.response`` over a full pitch of impacts.

Averaging: every plane's response is re-indexed by the electron's start
position relative to *that plane's* wires (nearest wire = offset 0), binned in
that position, and averaged over all slices.  The result is the per-plane,
impact-binned 2D response the slice model implies, in the form Wire-Cell
uses.  The slice at ``(m, z) = (0, 0)`` has no shift: it is the aligned 2D
model, saved alongside for comparison.
"""
import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ANGLES = {"u": -35.707, "v": 35.707}
PLANES = ["u", "v", "w"]


def _job(args):
    drift_cfg, weight_cfg, vw, offsets, impacts, tmax, tick = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    from firep import config as C, train as T, response as RS

    idx = {}
    base = C.load_with_overrides(drift_cfg, ())
    for i, e in enumerate(base.electrodes):
        idx[e.name] = i
    sets = ["model.final_init_scale=0", "train.steps=0", "train.device=cpu"]
    sets += [f"electrodes.{idx[n]}.lattice.offset={offsets[n]}" for n in offsets]
    dsets = list(sets) + ([f"electrodes.{idx['w']}.bias={vw}"] if vw is not None else [])
    cd = C.load_with_overrides(drift_cfg, tuple(dsets))
    model, geom, _, _ = T.train(cd)
    ws = []
    for pl in PLANES:
        cw = C.load_with_overrides(weight_cfg, tuple(sets + [f"problem.weighting.electrode={pl}"]))
        m, g, _, _ = T.train(cw)
        hot = [c for c in g.conductors if c.potential != 0.0][0]
        ws.append(RS.WeightingSolution(plane=pl, cfg=cw, geom=g, model=m, unit=hot.potential,
                                       sense_x=hot.x, sense_y=hot.y,
                                       pitch=cw.electrode(pl).lattice.pitch))
    cm = RS.CombinedModel(cd, geom, model, ws)
    r = RS.response(cm, impacts=impacts, y_start=100.0, half_pitch=False,
                    max_time=tmax, tick=tick)
    nt = int(round(tmax / tick))
    cur = np.zeros(r.current.shape[:3] + (nt,))
    k = min(nt, r.current.shape[3])
    cur[..., :k] = r.current[..., :k]
    return dict(current=cur, planes=r.planes, offsets=r.offsets, impact=r.impact,
                landed=np.array(r.landed, dtype=str), integrated=r.integrated,
                agreement=r.agreement)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("drift")
    ap.add_argument("weight")
    ap.add_argument("out")
    ap.add_argument("--vw", type=float, default=None)
    ap.add_argument("--nwires", type=int, default=8)
    ap.add_argument("--nz", type=int, default=8)
    ap.add_argument("--impacts", type=int, default=41)
    ap.add_argument("--bins", type=int, default=20)
    ap.add_argument("--tmax", type=float, default=120.0)
    ap.add_argument("--tick", type=float, default=0.1)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from firep import config as C, crossed as X
    cfg = C.load_with_overrides(a.drift, ())
    planes = X.planes_from_config(cfg, angles=ANGLES)
    pitch = next(p.pitch for p in planes if p.name == "w")
    zper = pitch / abs(math.sin(math.radians(ANGLES["v"])))
    slices = [(m, (j / a.nz) * zper) for m in range(a.nwires) for j in range(a.nz)]
    tasks = []
    for m, z in slices:
        off = X.slice_offsets(planes, "w", m, z)
        off = {n: float(off[n]) for n in ("u", "v")}
        tasks.append((a.drift, a.weight, a.vw, off, a.impacts, a.tmax, a.tick))

    nt = int(round(a.tmax / a.tick))
    edges = np.linspace(-0.5, 0.5, a.bins + 1)
    nb = a.bins
    acc, cnt, chg, land = None, None, None, None
    labels = ["u", "v", "w", "ground", "g"]
    aligned = None
    with ProcessPoolExecutor(a.jobs) as ex:
        for (m, z), task, r in zip(slices, tasks, ex.map(_job, tasks)):
            offs = r["offsets"]
            nw = len(offs)
            if acc is None:
                acc = np.zeros((len(PLANES), nw, nb, nt))
                chg = np.zeros((len(PLANES), nw, nb))
                cnt = np.zeros((len(PLANES), nb))
                land = np.zeros((len(PLANES), nb, len(labels)))
            if m == 0 and z == 0.0:
                aligned = r
            u = r["impact"] / pitch                     # relative to the W wire
            for ip, pl in enumerate(r["planes"]):
                d = task[3].get(pl, 0.0) / pitch       # this plane's lattice shift
                rel = u - d
                n = np.round(rel).astype(int)           # nearest wire of this plane
                rel = rel - n
                b = np.clip(np.digitize(rel, edges) - 1, 0, nb - 1)
                for ii in range(len(u)):
                    # wire k of the response counted from the sensing wire at d;
                    # re-index from the electron's nearest wire, d + n.
                    src = np.arange(nw)
                    dst = src - n[ii]
                    ok = (dst >= 0) & (dst < nw)
                    acc[ip, dst[ok], b[ii]] += r["current"][ip, src[ok], ii]
                    chg[ip, dst[ok], b[ii]] += r["integrated"][ip, src[ok], ii]
                    cnt[ip, b[ii]] += 1
                    lab = r["landed"][ii]
                    if lab in labels:
                        land[ip, b[ii], labels.index(lab)] += 1
            print(f"slice m={m} z={z:.2f}: offsets {task[3]}, Ramo agreement "
                  f"{r['agreement']:.3g}", flush=True)

    mean = acc / np.maximum(cnt, 1)[:, None, :, None]
    q = chg / np.maximum(cnt, 1)[:, None, :]
    out = dict(planes=np.array(PLANES), offsets=aligned["offsets"], bins=edges,
               time=(np.arange(nt) + 0.5) * a.tick, current=mean, charge=q, count=cnt,
               landed=land / np.maximum(cnt, 1)[:, :, None], labels=np.array(labels),
               vw=np.nan if a.vw is None else a.vw,
               aligned_current=aligned["current"], aligned_impact=aligned["impact"] / pitch,
               aligned_integrated=aligned["integrated"], aligned_landed=aligned["landed"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)


if __name__ == "__main__":
    main()
