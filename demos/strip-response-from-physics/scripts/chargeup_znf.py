#!/usr/bin/env python3
"""The charged-up equilibrium of the boards solved directly, as a boundary
condition: zero normal field on the charged part of the exposed surface.

    chargeup_znf.py OUT.npz [options as chargeup.py]

In equilibrium a perfect insulator holds charge only where electrons arrived,
the charge is negative, and where there is charge no field line from the
liquid argon ends on the surface: the normal field on the liquid-argon side
is zero.  Elsewhere on the exposed surface the field must not bring
electrons in.  This is a complementarity problem, solved here by an active
set S of charged surface nodes:

1. trace a batch of electrons from y = 30 mm; add to S the exposed nodes
   they reach (widened by ``--dilate`` grid spacings) where the field points
   into the surface;
2. solve the field with zero normal field on the liquid-argon side of the
   nodes of S (fv.FVProblem.solve_neumann); the charge each node of S then
   carries follows from its full flux balance;
3. drop from S the nodes that would need positive charge, and re-solve;

until fewer than ``--stop`` of the electrons end on a board.  Output as
chargeup.py's.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdvd as P  # noqa: E402
import fv  # noqa: E402
from chargeup import surface, starts, tracer, fractions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--geom", default="fr4", choices=["fr4", "slots", "slice"])
    ap.add_argument("--z0", type=float, default=0.0)
    ap.add_argument("--medium", default="fr4", choices=["fr4", "lar"])
    ap.add_argument("--h", type=float, default=0.05)
    ap.add_argument("--vw", type=float, default=P.plane("w").potential)
    ap.add_argument("--vv", type=float, default=P.plane("v").potential)
    ap.add_argument("--efield", type=float, default=P.E_DRIFT)
    ap.add_argument("--radius", type=float, default=P.R_HOLE)
    ap.add_argument("--grid", default="72,40")
    ap.add_argument("--batch", type=int, default=3000)
    ap.add_argument("--dilate", type=float, default=3.0)
    ap.add_argument("--stop", type=float, default=0.002)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("--margin", type=float, default=0.0,
                    help="repelling normal field on the charged surface [V/mm] (0: exactly zero)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    P.R_HOLE = a.radius
    log = lambda x: print(json.dumps(x), flush=True)  # noqa: E731
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    pr = fv.FVProblem("drift", a.medium, a.h, device=a.device, geom=a.geom, z0=a.z0)
    pots = {p.name: p.potential for p in P.PLANES}
    pots.update(w=a.vw, v=a.vv)
    v_cath = P.plane("shield").potential - a.efield * (P.Y_HI - P.plane("shield").y)
    pr.set_values(pots, v_cath)
    V, it0, _ = pr.solve(tol=1e-8)
    log(dict(setup_s=round(time.time() - t0, 1), cg=it0, nodes=int(np.prod(pr.shape))))
    idx, pos, nrm = surface(pr)
    two_d = pr.shape[2] == 1
    pc = pos.cpu().numpy().copy()
    pc[:, 0] %= pr.Lx
    if not two_d:
        pc[:, 2] %= pr.Lz
    tree = cKDTree(pc, boxsize=[pr.Lx, 1e9, pr.Lz if not two_d else 1e9])
    c, s_ = math.cos(math.radians(pr.theta)), math.sin(math.radians(pr.theta))
    S = torch.zeros(pr.shape, dtype=torch.bool, device=pr.dev)
    q = torch.zeros(pr.shape, device=pr.dev, dtype=pr.dt)
    n1, n2 = (int(v) for v in a.grid.split(","))

    def landing(V, store=False):
        st = starts(pr, n1, n2, 100.0)
        return st, tracer(pr, fv.FVVolume(pr.solution(V)), st, store)

    st_b, r_b = landing(V)
    log(dict(stage="before", landing=fractions(r_b.label)))
    hist = []
    for rnd in range(1, a.rounds + 1):
        tr = time.time()
        vol = fv.FVVolume(pr.solution(V))
        r = tracer(pr, vol, starts(pr, 0, 0, 30.0, rng, a.batch))
        onb = r.label == "fr4"
        frac = float(onb.mean())
        row = dict(round=rnd, board=100 * frac, S=int(S.sum()), q_total=float(q.sum()))
        if frac < a.stop:
            row["done"] = True
            hist.append(row)
            log(row)
            break
        e = r.end[onb].copy()
        if two_d:
            e[:, 2] = pr.zl[0]
        el = np.column_stack((c * e[:, 0] - s_ * e[:, 2], e[:, 1], s_ * e[:, 0] + c * e[:, 2]))
        el[:, 0] %= pr.Lx
        if not two_d:
            el[:, 2] %= pr.Lz
        _, k = tree.query(el)
        cand = np.unique(np.concatenate([np.asarray(nb, int) for nb in
                                         tree.query_ball_point(pc[np.unique(k)], a.dilate * pr.hx)]))
        # keep the candidates whose field points into the surface
        ph = pos[cand] + 0.5 * pr.hx * nrm[cand]
        xp, zp = pr.to_phys(ph[:, 0], ph[:, 2])
        Ef = vol.field(torch.stack((xp, ph[:, 1], zp), 1).to(torch.float64)).double()
        En = (c * Ef[:, 0] - s_ * Ef[:, 2]) * nrm[cand, 0] + Ef[:, 1] * nrm[cand, 1] + \
             (s_ * Ef[:, 0] + c * Ef[:, 2]) * nrm[cand, 2]
        add = cand[(En > 0).cpu().numpy()]
        ii = idx[add]
        S[ii[:, 0], ii[:, 1], ii[:, 2]] = True
        its, dropped = 0, 0
        for _ in range(10):
            g = None if a.margin == 0 else torch.full(pr.shape, -P.EPS_LAR * a.margin * pr.hx * pr.hz,
                                                       device=pr.dev, dtype=pr.dt)
            V, q, it, rr = pr.solve_neumann(S, x0=V, tol=a.tol, g=g)
            its += it
            pos_q = S & (q > 1e-9 * float(q.abs().max().clamp_min(1e-30)))
            if not pos_q.any():
                break
            dropped += int(pos_q.sum())
            S &= ~pos_q
        row.update(added=int(len(add)), dropped=dropped, S=int(S.sum()), q_total=float(q.sum()), iters=its,
                   rel_residual=rr, s=round(time.time() - tr, 1))
        hist.append(row)
        log(row)
    st_a, r_a = landing(V, store=True)
    summary = dict(method="znf", margin=a.margin, dilate=a.dilate, geom=a.geom, z0=a.z0, medium=a.medium, h=a.h, vw=a.vw, vv=a.vv,
                   efield=a.efield, radius=a.radius, v_cathode=v_cath, rounds=len(hist),
                   converged=bool(hist and hist[-1].get("done")), landing_before=fractions(r_b.label),
                   landing_after=fractions(r_a.label), q_total=float(q.sum()), charged_nodes=int(S.sum()),
                   wall_s=time.time() - t0)
    w = r_a.label == "w"
    summary["time_w_q"] = np.quantile(r_a.time[w], [0.05, 0.5, 0.95]).tolist() if w.any() else []
    log(summary)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sel = np.linspace(0, len(st_a) - 1, 60).astype(int)
    np.savez(out, V=V.float().cpu().numpy(), y=pr.y, q=q.float().cpu().numpy(), start=st_a,
             label_before=r_b.label, label=r_a.label, time=r_a.time, end=r_a.end,
             paths=np.array([r_a.paths[i][::2] for i in sel], dtype=object), summary=json.dumps(summary),
             hist=json.dumps(hist),
             meta=json.dumps(dict(problem="drift", model="fr4" if a.geom == "fr4" else a.geom, theta=pr.theta,
                                  Lx=pr.Lx, Lz=pr.Lz, hx=pr.hx, hz=pr.hz, h=a.h, iterations=0, rel_residual=0.0)))
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
