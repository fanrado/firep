#!/usr/bin/env python3
"""The charged-up equilibrium of the boards' exposed surfaces.

    chargeup.py OUT.npz [--geom fr4|slots|slice] [--z0 Z] [--medium fr4|lar]
                [--h 0.05] [--vw 1000] [--vv 0] [--efield 50] [--radius 1.25]
                [--initial CHARGE.npz] [--grid 72,40] [--device cuda:0]

FR4 is taken to be a perfect insulator.  An electron that ends on a board's
material (a hole wall, or a board face between strips) stays there, and
the negative charge grows until no drift field line ends on the board.  The
charging is simulated: each round traces a batch of electrons from y = 30 mm
in the current field.  The fed region is the exposed surface nodes that the
round's electrons reached, widened by ``--dilate`` grid spacings (field
lines feed regions; a batch samples them).  Every fed node then gains the
charge that cancels a fraction of the normal field on its liquid-argon
side,

    dq = -beta (eps_LAr + eps_board) max(E . n, 0) A,

with n the surface's normal into the liquid argon and A the node's share of
surface; the field of all deposited charge is then re-solved (finite
volumes, warm-started).  Charge only accumulates, and only where electrons
arrive, as in the real process.  Rounds stop when fewer than ``--stop`` of
the electrons end on a board.

``--initial``: start from the charge of a previous equilibrium (history:
the charge is not removed when voltages change).  OUT holds the final
potential, the charge, the history of the rounds, and the landing from
y = 100 mm on a regular grid of start points, before and after charging.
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
from firep import strips as S  # noqa: E402


def surface(pr):
    """Exposed board-surface nodes: free nodes touching both board and
    non-board cells.  Returns their indices (n, 3), local positions (n, 3)
    and unit normals into the liquid argon (n, 3, local frame)."""
    B = pr.board.to(torch.float32)
    ny, nx, nz = pr.shape
    Bp = torch.cat((torch.zeros_like(B[:1]), B, torch.zeros_like(B[:1])), 0)   # (ny+1): cells below/above node j
    cnt = torch.zeros(pr.shape, device=pr.dev)
    nvec = torch.zeros(pr.shape + (3,), device=pr.dev)
    for dj, sy in ((0, -1.0), (1, 1.0)):            # cell row j-1 (below, dj=0) or j (above)
        Cj = Bp[dj:dj + ny]
        for di, sx in ((0, 1.0), (1, -1.0)):        # roll 0: cell i (to +x); roll 1: cell i-1 (to -x)
            for dk, sz in ((0, 1.0), (1, -1.0)):
                C = torch.roll(torch.roll(Cj, di, 1), dk, 2)
                cnt += C
                # vector from the node to the cell centre, weighted by (non-board - board)
                w = (1 - 2 * C)
                nvec[..., 0] += w * sx
                nvec[..., 1] += w * sy
                nvec[..., 2] += w * sz * (1.0 if nz > 1 else 0.0)
    ncell = 8.0
    exposed = (cnt > 0) & (cnt < ncell) & pr.free
    idx = torch.nonzero(exposed)
    n = nvec[exposed]
    n = n / torch.linalg.vector_norm(n, dim=1, keepdim=True).clamp_min(1e-9)
    y = torch.as_tensor(pr.y, device=pr.dev, dtype=torch.float64)
    pos = torch.stack((idx[:, 1].double() * pr.hx, y[idx[:, 0]],
                       (idx[:, 2].double() * pr.hz if nz > 1 else torch.full_like(idx[:, 2].double(), pr.zl[0]))), 1)
    return idx, pos, n


def starts(pr, n1, n2, y0, rng=None, n=None):
    two_d = pr.shape[2] == 1
    if rng is None:
        s, t = np.meshgrid((np.arange(n1) + 0.5) / n1, (np.arange(n2) + 0.5) / n2, indexing="ij")
        s, t = s.ravel(), t.ravel()
    else:
        s, t = rng.uniform(size=n), rng.uniform(size=n)
    if two_d:
        return np.column_stack((s * pr.Lx, np.full(len(s), y0), np.full(len(s), pr.zl[0])))
    x, z = pr.to_phys(s * pr.Lx, t * pr.Lz)
    return np.column_stack((x, np.full(len(s), y0), z))


def tracer(pr, vol, start, store=False):
    layers = [S.Layer(p.name, p.y, P.layer_sdf(p, pr.geom if pr.geom != "fr4" else "fr4", pr.z0), None)
              for p in P.PLANES]
    r = S.trace(vol, start, boards=P.BOARDS, open_sdf=fv.staircase_open(pr.geom, pr.z0, pr.hx, pr.hz, pr.shape[1], pr.shape[2],
                                                                     pr.theta), layers=layers,
                   y_lo=P.Y_LO, y_hi=P.Y_HI, land_tol=0.5 * pr.hx, store_every=1 if store else 0)
    r.label = fv.relabel_rims(r.label, r.end, pr.hx, pr.geom, pr.z0)
    return r


def fractions(labels):
    names, counts = np.unique(labels, return_counts=True)
    return {str(k): float(100 * c / len(labels)) for k, c in zip(names, counts)}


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
    ap.add_argument("--initial", default=None)
    ap.add_argument("--grid", default="72,40")
    ap.add_argument("--batch", type=int, default=3000)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--dilate", type=float, default=3.0, help="fed-region radius [grid spacings]")
    ap.add_argument("--stop", type=float, default=0.002)
    ap.add_argument("--rounds", type=int, default=150)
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
    V0, it0, rr0 = pr.solve(tol=1e-8)
    log(dict(setup_s=round(time.time() - t0, 1), cg=it0, nodes=int(np.prod(pr.shape))))
    idx, pos, nrm = surface(pr)
    nsurf = len(idx)
    eps_b = P.EPS_FR4 if a.medium == "fr4" else P.EPS_LAR
    two_d = pr.shape[2] == 1
    area = pr.hx * pr.hz
    # nearest exposed node to a landing point (local frame; periodic across)
    box = [pr.Lx, 1e9, pr.Lz if not two_d else 1e9]
    pc = pos.cpu().numpy().copy()
    pc[:, 0] %= pr.Lx
    if not two_d:
        pc[:, 2] %= pr.Lz
    tree = cKDTree(pc, boxsize=box)
    q = torch.zeros(pr.shape, device=pr.dev, dtype=pr.dt)
    fed = np.zeros(nsurf, bool)
    if a.initial:
        z = np.load(a.initial)
        qi = torch.as_tensor(z["q"], device=pr.dev, dtype=pr.dt)
        assert qi.shape == q.shape, "initial charge on a different grid"
        q = qi
    Vq = pr.solve(q=q, homogeneous=True, tol=1e-9)[0] if a.initial else torch.zeros_like(V0)
    lt = 0.5 * pr.hx

    def landing(V, store=False):
        vol = fv.FVVolume(pr.solution(V))
        n1, n2 = (int(v) for v in a.grid.split(","))
        st = starts(pr, n1, n2, 100.0)
        r = tracer(pr, vol, st, store)
        return st, r

    st_before, r_before = landing(V0 + Vq)
    log(dict(stage="before", landing=fractions(r_before.label)))
    hist = []
    for rnd in range(1, a.rounds + 1):
        tr = time.time()
        V = V0 + Vq
        vol = fv.FVVolume(pr.solution(V))
        st = starts(pr, 0, 0, 30.0, rng, a.batch)
        r = tracer(pr, vol, st)
        onb = r.label == "fr4"
        frac = float(onb.mean())
        row = dict(round=rnd, board=100 * frac, q_total=float(q.sum()), charged=int((q != 0).sum()))
        if frac < a.stop:
            row["done"] = True
            hist.append(row)
            log(row)
            break
        e = r.end[onb].copy()
        if two_d:
            e[:, 2] = pr.zl[0]
        # back to the local frame
        c, s_ = math.cos(math.radians(pr.theta)), math.sin(math.radians(pr.theta))
        el = np.column_stack((c * e[:, 0] - s_ * e[:, 2], e[:, 1], s_ * e[:, 0] + c * e[:, 2]))
        el[:, 0] %= pr.Lx
        if not two_d:
            el[:, 2] %= pr.Lz
        _, k = tree.query(el)
        hit = np.unique(k)
        # the fed region: the nodes this round's electrons reached, widened by
        # the dilation radius (field lines feed regions; the batch samples
        # them).  Only where electrons are still arriving does charge grow.
        fed[:] = False
        for nb in tree.query_ball_point(pc[hit], a.dilate * pr.hx):
            fed[nb] = True
        fi = np.flatnonzero(fed)
        # normal field on the liquid-argon side of each fed node
        ph = pos[fi] + 0.5 * pr.hx * nrm[fi]
        xp, zp = pr.to_phys(ph[:, 0], ph[:, 2])
        Ef = torch.cat([vol.field(torch.stack((xp[i:i + 2 ** 18], ph[i:i + 2 ** 18, 1], zp[i:i + 2 ** 18]), 1)
                                  .to(torch.float64)).double() for i in range(0, len(fi), 2 ** 18)])
        Exl = c * Ef[:, 0] - s_ * Ef[:, 2]
        Ezl = s_ * Ef[:, 0] + c * Ef[:, 2]
        En = Exl * nrm[fi, 0] + Ef[:, 1] * nrm[fi, 1] + Ezl * nrm[fi, 2]
        dq = -a.beta * (P.EPS_LAR + eps_b) * En.clamp_min(0.0) * area
        ii = idx[fi]
        q[ii[:, 0], ii[:, 1], ii[:, 2]] += dq
        Vq, cg, rr = pr.solve(q=q, x0=Vq, homogeneous=True, tol=1e-7)
        pos_ = En > 0
        row.update(hit=int(len(hit)), fed=int(len(fi)),
                   En_rms=float(En[pos_].pow(2).mean().sqrt()) if pos_.any() else 0.0,
                   cg=cg, s=round(time.time() - tr, 1))
        hist.append(row)
        log(row)
    V = V0 + Vq
    st_after, r_after = landing(V, store=True)
    summary = dict(geom=a.geom, z0=a.z0, medium=a.medium, h=a.h, vw=a.vw, vv=a.vv, efield=a.efield,
                   radius=a.radius, v_cathode=v_cath, surface_nodes=nsurf, rounds=len(hist),
                   converged=bool(hist and hist[-1].get("done")), initial=a.initial,
                   landing_before=fractions(r_before.label), landing_after=fractions(r_after.label),
                   q_total=float(q.sum()), wall_s=time.time() - t0)
    w = r_after.label == "w"
    summary["time_w_q"] = np.quantile(r_after.time[w], [0.05, 0.5, 0.95]).tolist() if w.any() else []
    log(summary)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sel = np.linspace(0, len(st_after) - 1, 60).astype(int)
    np.savez(out, V=V.float().cpu().numpy(), y=pr.y, q=q.float().cpu().numpy(),
             start=st_after, label_before=r_before.label, label=r_after.label, time=r_after.time,
             end=r_after.end, paths=np.array([r_after.paths[i][::2] for i in sel], dtype=object),
             summary=json.dumps(summary), hist=json.dumps(hist),
             meta=json.dumps(dict(problem="drift", model="fr4" if a.geom == "fr4" else a.geom, theta=pr.theta,
                                  Lx=pr.Lx, Lz=pr.Lz, hx=pr.hx, hz=pr.hz, h=a.h, iterations=0, rel_residual=0.0)))
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
