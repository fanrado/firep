#!/usr/bin/env python3
"""A SIREN correction for the FR4 model: the layered basis of solid boards
plus networks that put the holes back.

    fr4_siren.py OUT.npz --fv FR4_DRIFT.npz [--single] [--steps 20000]
                 [--device cuda:0]

``B_c`` is the drift solution with solid boards (FR4 everywhere between the
board faces, the layered Green's function): it satisfies the field equation
and every interface condition except inside the holes, which it fills with
FR4.  The correction is ``sigma N_r`` in each of three regions ``r``: A, the
liquid argon outside the boards (multiplied by the face envelope 4t(1-t));
B, the board material; C, the hole interiors (liquid argon).  The loss:

    PDE      <(l^2 lap N_r / sigma)^2>                  in each region
    copper   <((B_c - V + N_r)/sigma)^2>                both sides (A and B)
    jump     <((N_i - N_j)/sigma)^2>                    on every interface
    flux     <((eps_i d_n(B_c + N_i) - eps_j d_n(B_c + N_j)) l/(eps_LAr sigma))^2>

with l = 1 mm, the scale of a hole.

with ``d_n`` the one-sided normal derivative.  The interfaces are the board
faces outside the copper (A-B where there is material, A-C across the hole
caps) and the hole walls (B-C).  ``B_c`` meets the flux condition on A-B by
construction; on the caps and the walls its mismatch is what the networks must
supply.  With ``--single`` one network serves all three regions (it cannot
have the kinks the interfaces need).  The result is compared with the
finite-volume FR4 solution at probes by region.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdvd as P  # noqa: E402
import fv  # noqa: E402
from train_siren import Encoding, lattice_vectors  # noqa: E402
from firep import strips as S  # noqa: E402

EPS = {0: P.EPS_LAR, 1: P.EPS_FR4, 2: P.EPS_LAR}       # true permittivity by region
REGION = {0: "A", 1: "B", 2: "C"}
FACES = (0.0, 3.2, 13.2, 16.4)                         # board faces (all carry copper)


def build_solid(h, H, device):
    """The drift problem with solid FR4 boards: copper sheets only, layered
    Green's function."""
    e1, e2 = P.cell_vectors("fr4", "drift")
    cell = S.Cell(e1, e2, int(round(math.hypot(*e1) / h)), int(round(math.hypot(*e2) / h)))
    layers = [S.Layer(p.name, p.y, P.layer_sdf(p, "fr4"), P.voltage_fn(p, "drift", None, "fr4"))
              for p in P.PLANES]
    ylo, yhi, vlo, vhi = P.faces("drift")
    ifc = sorted({b for bd in P.BOARDS for b in bd})
    eps = [P.EPS_FR4 if any(b0 < 0.5 * (lo + hi) < b1 for b0, b1 in P.BOARDS) else P.EPS_LAR
           for lo, hi in zip([ylo] + ifc, ifc + [yhi])]
    green = S.Green(ylo, yhi, ifc, eps)
    coarse = (int(round(math.hypot(*e1) / H)), int(round(math.hypot(*e2) / H)))
    return S.SheetStack(cell, layers, green, vlo, vhi, coarse, device=device)


def hole_dist(x, z):
    """Distance to the nearest hole centre (torch)."""
    k0 = torch.round(x / P.D)
    best = None
    for dk in (-1.0, 0.0, 1.0):
        k = k0 + dk
        par = torch.remainder(k, 2.0)
        j = torch.round(z / P.A - 0.5 * par)
        d = torch.hypot(x - k * P.D, z - (j + 0.5 * par) * P.A)
        best = d if best is None else torch.minimum(best, d)
    return best


def region_of(xyz):
    """0 (A), 1 (B) or 2 (C) for each point."""
    y = xyz[:, 1]
    inb = torch.zeros_like(y, dtype=torch.bool)
    for b0, b1 in P.BOARDS:
        inb = inb | ((y > b0) & (y < b1))
    hole = hole_dist(xyz[:, 0], xyz[:, 2]) < P.R_HOLE
    return torch.where(inb, torch.where(hole, 2, 1), 0)


def probe_set(n=300, seed=3):
    """Probes by region, more than 0.2 mm from copper: below W, in the holes
    and in the material of each board, between the boards, above the shield."""
    e1, e2 = P.cell_vectors("fr4", "drift")
    regions = {"below W": (-6, -0.5, None), "board 2 holes": (0.4, 2.8, "hole"), "board 2 FR4": (0.4, 2.8, "fr4"),
               "between boards": (4.0, 12.4, None), "board 1 holes": (13.6, 16.0, "hole"),
               "board 1 FR4": (13.6, 16.0, "fr4"), "above shield": (17.5, 28.0, None)}
    prng = np.random.default_rng(seed)
    probes = {}
    for k, (y0, y1, kind) in regions.items():
        pts = []
        while sum(len(p) for p in pts) < n:
            x = prng.uniform(0, e1[0], 1200); zz = prng.uniform(0, e2[1], 1200); y = prng.uniform(y0, y1, 1200)
            ok = np.ones(len(x), bool)
            if kind == "hole":
                ok &= P.hole_distance(x, zz) < P.R_HOLE - 0.2
            if kind == "fr4":
                ok &= P.hole_distance(x, zz) > P.R_HOLE + 0.2
            for p in P.PLANES:
                ok &= np.hypot(y - p.y, np.maximum(P.sdf_full(p)(x, zz), 0)) > 0.2
            pts.append(np.column_stack((x[ok], y[ok], zz[ok])))
        probes[k] = np.vstack(pts)[:n]
    return probes


class Net(nn.Module):
    """``scale * N(enc(r)) * env(y)``: env = 4t(1-t) for region A, 1 inside
    the boards.  :meth:`jet` gives the value, gradient and Laplacian by
    forward propagation through the sine layers."""

    def __init__(self, enc, hidden, layers, omega, scale, ylo, yhi, envelope):
        super().__init__()
        from firep.siren import Siren
        self.enc = enc
        self.net = Siren(enc.out_features, hidden, layers, omega, omega, final_init_scale=0.01)
        self.scale, self.ylo, self.yhi, self.envelope = float(scale), float(ylo), float(yhi), envelope

    def jet(self, xyz):
        e = self.enc
        G = e.G
        ph = xyz[:, 0:1] * G[None, :, 0] + xyz[:, 2:3] * G[None, :, 1]
        sn, cs = torch.sin(ph), torch.cos(ph)
        g2 = (G * G).sum(1)[None, :]
        u = e.ky * (xyz[:, 1:2] - e.yp[None, :])
        sech, tanh = 1.0 / torch.cosh(u), torch.tanh(u)
        n = len(xyz)
        zG, zP = torch.zeros_like(sn), torch.zeros_like(sech)
        one = torch.ones((n, 1), dtype=xyz.dtype, device=xyz.device)
        h = torch.cat((sn, cs, sech, (xyz[:, 1:2] - e.yc) / e.yr), 1)
        gx = torch.cat((cs * G[None, :, 0], -sn * G[None, :, 0], zP, 0 * one), 1)
        gz = torch.cat((cs * G[None, :, 1], -sn * G[None, :, 1], zP, 0 * one), 1)
        gy = torch.cat((zG, zG, -e.ky * sech * tanh, one / e.yr), 1)
        lp = torch.cat((-g2 * sn, -g2 * cs, e.ky ** 2 * sech * (1.0 - 2.0 * sech * sech), 0 * one), 1)
        for layer in self.net.body:
            w, lin = layer.omega, layer.linear
            z = w * lin(h)
            zx, zy, zz = (w * (g @ lin.weight.T) for g in (gx, gy, gz))
            zl = w * (lp @ lin.weight.T)
            s_, c_ = torch.sin(z), torch.cos(z)
            gx, gy, gz = c_ * zx, c_ * zy, c_ * zz
            lp = c_ * zl - s_ * (zx * zx + zy * zy + zz * zz)
            h = s_
        W = self.net.head.weight.T
        N = (h @ W + self.net.head.bias)[:, 0]
        Nx, Ny, Nz, lN = (gx @ W)[:, 0], (gy @ W)[:, 0], (gz @ W)[:, 0], (lp @ W)[:, 0]
        s = self.scale
        if not self.envelope:
            return s * N, s * Nx, s * Ny, s * Nz, s * lN
        H = self.yhi - self.ylo
        t = (xyz[:, 1] - self.ylo) / H
        env, denv, d2env = 4 * t * (1 - t), 4 * (1 - 2 * t) / H, -8.0 / H ** 2
        return (s * env * N, s * env * Nx, s * (env * Ny + denv * N), s * env * Nz,
                s * (env * lN + 2 * denv * Ny + d2env * N))


def pick(nets, reg, xyz):
    """The jet of the region's network at each point."""
    outs = None
    done = {}
    for r in (0, 1, 2):
        m = nets[r]
        if id(m) not in done:
            done[id(m)] = m.jet(xyz)
        j = done[id(m)]
        if outs is None:
            outs = [torch.zeros_like(c) for c in j]
        sel = reg == r
        outs = [torch.where(sel, c, o) for c, o in zip(j, outs)]
    return outs


def jet_side(nets, r, xyz):
    """The jet of region ``r``'s network (``r`` a tensor of region indices)."""
    return pick(nets, r, xyz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--fv", required=True, help="saved finite-volume FR4 drift solution (solve.py)")
    ap.add_argument("--single", action="store_true", help="one network for all three regions")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--omega", type=float, default=30.0)
    ap.add_argument("--kmax", type=float, default=2 * math.pi / 1.0)
    ap.add_argument("--scale", type=float, default=10.0, help="sigma [V]")
    ap.add_argument("--h", type=float, default=0.025)
    ap.add_argument("--H", type=float, default=0.05)
    ap.add_argument("--fit-iters", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-final", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clip (0: none)")
    ap.add_argument("--n", type=int, default=4096, help="points per sample group")
    ap.add_argument("--w-pde", type=float, default=1.0)
    ap.add_argument("--w-cu", type=float, default=10.0)
    ap.add_argument("--w-jump", type=float, default=10.0)
    ap.add_argument("--w-flux", type=float, default=1.0)
    ap.add_argument("--rim", type=float, default=0.1, help="interface points nearer a copper edge "
                    "than this [mm] are left out of the flux term")
    ap.add_argument("--n-wall", type=int, default=60000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20261014)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    f32 = torch.float32
    rng = np.random.default_rng(a.seed)
    log = lambda x: print(json.dumps(x), flush=True)  # noqa: E731

    # -- the solid-board basis ---------------------------------------------------
    t0 = time.time()
    st = build_solid(a.h, a.H, dev)
    fit = st.fit(iters=a.fit_iters, tol=1e-12)
    log(dict(basis="solid", node_rms=fit.residual_rms, iterations=fit.iterations, s=time.time() - t0))
    span = max(p.potential for p in P.PLANES) - P.V_CATHODE
    pitch = 2 * P.D

    # copper nodes and B_c - V there
    res = st.residuals()
    cu_xyz, cu_res = [], []
    for sh, L, r in zip(st.sheets, st.layers, res):
        m = sh.rows.cpu().numpy()
        cu_xyz.append(np.column_stack((st.x[m], np.full(m.sum(), L.y), st.z[m])))
        cu_res.append(r.cpu().numpy()[m])
    cu_xyz = torch.as_tensor(np.vstack(cu_xyz), device=dev, dtype=f32)
    cu_res = torch.as_tensor(np.concatenate(cu_res), device=dev, dtype=f32)

    # copper-edge nodes for near-edge sampling
    edge = []
    for L in st.layers:
        m = np.abs(L.sdf(st.x, st.z)) < st.h
        edge.append(np.column_stack((st.x[m], np.full(m.sum(), L.y), st.z[m])))
    edge = torch.as_tensor(np.vstack(edge), device=dev, dtype=f32)

    # -- interface pools ---------------------------------------------------------
    # board faces outside the copper: one-sided dB/dy from the exact plane sums
    fx, fy, fz, flo, fhi, dlo, dhi, fedge = ([] for _ in range(8))
    xg = torch.as_tensor(st.x, device=dev)
    zg = torch.as_tensor(st.z, device=dev)
    hd = hole_dist(xg, zg).cpu().numpy().ravel()
    for L in st.layers:
        sd = L.sdf(st.x, st.z).ravel()
        m = sd > 0
        board_above = any(abs(L.y - b0) < 1e-9 for b0, _ in P.BOARDS)
        _, _, dyb, _ = st.plane(L.y, grad=True, side=-1)
        _, _, dya, _ = st.plane(L.y, grad=True, side=+1)
        inner = np.where(hd < P.R_HOLE, 2, 1)
        rlo = np.zeros(sd.shape, int) if board_above else inner
        rhi = inner if board_above else np.zeros(sd.shape, int)
        fx.append(st.x.ravel()[m]), fz.append(st.z.ravel()[m]), fy.append(np.full(m.sum(), L.y))
        flo.append(rlo[m]), fhi.append(rhi[m])
        dlo.append(dyb.cpu().numpy().ravel()[m]), dhi.append(dya.cpu().numpy().ravel()[m])
        fedge.append(sd[m])
    T = lambda v, dt=f32: torch.as_tensor(np.concatenate(v), device=dev, dtype=dt)  # noqa: E731
    face = dict(xyz=torch.stack((T(fx), T(fy), T(fz)), 1), lo=T(flo, torch.long), hi=T(fhi, torch.long),
                dlo=T(dlo), dhi=T(dhi), edge=T(fedge), n=torch.stack((0 * T(fx), 1 + 0 * T(fx), 0 * T(fx)), 1))
    # hole walls: dB/dr by central differences of the direct mode sums
    e1, e2 = P.cell_vectors("fr4", "drift")
    centres = np.array([(k * P.D, (j + 0.5 * (k % 2)) * P.A) for k in range(int(round(e1[0] / P.D)))
                        for j in range(int(round(e2[1] / P.A)))])
    nw = a.n_wall
    c = centres[rng.integers(0, len(centres), nw)]
    th = rng.uniform(0, 2 * math.pi, nw)
    b = rng.integers(0, 2, nw)
    yw = np.array([rng.uniform(*P.BOARDS[k]) for k in b])
    cx, cz = np.cos(th), np.sin(th)
    t0 = time.time()
    xw, zw = c[:, 0] + P.R_HOLE * cx, c[:, 1] + P.R_HOLE * cz
    # the solid-board field is smooth across the wall: exact planes through
    # each board, interpolated (the planes stop short of the faces)
    ys_b = np.concatenate([np.linspace(b0 + 1e-3, b1 - 1e-3, int(round((b1 - b0) / a.h)) + 1) for b0, b1 in P.BOARDS])
    vol = S.Volume(st, ys_b, dtype=torch.float64)
    Ew = vol.field(torch.as_tensor(np.column_stack((xw, yw, zw)), device=dev, dtype=torch.float64)).cpu().numpy()
    dbdr = -(Ew[:, 0] * cx + Ew[:, 2] * cz)
    del vol
    log(dict(wall_pool=nw, s=time.time() - t0))
    dface = np.array([min(y - P.BOARDS[k][0], P.BOARDS[k][1] - y) for y, k in zip(yw, b)])
    A_ = lambda v, dt=f32: torch.as_tensor(v, device=dev, dtype=dt)  # noqa: E731
    wall = dict(xyz=torch.stack((A_(xw), A_(yw), A_(zw)), 1), lo=A_(np.full(nw, 2), torch.long),
                hi=A_(np.full(nw, 1), torch.long), dlo=A_(dbdr), dhi=A_(dbdr), edge=A_(dface),
                n=torch.stack((A_(cx), 0 * A_(cx), A_(cz)), 1))
    # "lo" is the hole side (C), "hi" the board (B); the normal points into B

    # -- networks ----------------------------------------------------------------
    G = lattice_vectors(st.cell, a.kmax, False)
    enc = Encoding(G, [L.y for L in st.layers], pitch, 0.5 * (st.y_lo + st.y_hi), 0.5 * (st.y_hi - st.y_lo))
    mk = lambda env: Net(enc, a.hidden, a.layers, a.omega, a.scale, st.y_lo, st.y_hi, env).to(dev, f32)  # noqa: E731
    if a.single:
        n0 = mk(True)
        nets = {0: n0, 1: n0, 2: n0}
    else:
        nets = {0: mk(True), 1: mk(False), 2: mk(False)}
    params = list({id(m): m for m in nets.values()}.values())
    params = [p for m in params for p in m.parameters()]
    epsT = torch.tensor([EPS[0], EPS[1], EPS[2]], device=dev, dtype=f32)
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    E = torch.as_tensor(st.cell.E, device=dev, dtype=f32)

    def uni(n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, device=dev, dtype=f32, generator=gen)

    def transverse(n):
        s, t = uni(n, 0, 1), uni(n, 0, 1)
        return s[:, None] * E[0] + t[:, None] * E[1]

    def collocation():
        n = a.n
        xz = transverse(n)
        yb = torch.cat((uni(n // 2, st.y_lo, st.y_hi), uni(n - n // 2, st.y_lo, 30.0)))
        bulk = torch.stack((xz[:, 0], yb, xz[:, 1]), 1)
        xz = transverse(n)
        k = (uni(n, 0, 1) < 0.5)
        yb = torch.where(k, uni(n, *P.BOARDS[0]), uni(n, *P.BOARDS[1]))
        board = torch.stack((xz[:, 0], yb, xz[:, 1]), 1)
        ci = torch.as_tensor(centres, device=dev, dtype=f32)[torch.randint(0, len(centres), (n,), device=dev,
                                                                           generator=gen)]
        rr = P.R_HOLE * uni(n, 0, 1).sqrt()
        tt = uni(n, 0, 2 * math.pi)
        yh = torch.where(uni(n, 0, 1) < 0.5, uni(n, *P.BOARDS[0]), uni(n, *P.BOARDS[1]))
        hole = torch.stack((ci[:, 0] + rr * torch.cos(tt), yh, ci[:, 1] + rr * torch.sin(tt)), 1)
        k = torch.randint(0, len(edge), (n,), device=dev, generator=gen)
        rho = st.h * 0.5 * (4.0 / (st.h * 0.5)) ** uni(n, 0, 1)
        phi, dirn = uni(n, 0, 2 * math.pi), uni(n, 0, 2 * math.pi)
        tr = rho * torch.cos(phi)
        near = edge[k] + torch.stack((tr * torch.cos(dirn), rho * torch.sin(phi), tr * torch.sin(dirn)), 1)
        return torch.cat((bulk, board, hole, near))

    # the loss in the correction's own units: potentials in sigma, lengths in
    # ell (the hole's scale), fluxes in eps_LAr sigma / ell
    ell = 1.0
    rs = ell ** 2 / a.scale
    fs = ell / (P.EPS_LAR * a.scale)
    vs = 1.0 / a.scale

    def iface_terms(pool, idx):
        xyz, lo, hi = pool["xyz"][idx], pool["lo"][idx], pool["hi"][idx]
        nrm = pool["n"][idx]
        Nl, gxl, gyl, gzl, _ = jet_side(nets, lo, xyz)
        Nh, gxh, gyh, gzh, _ = jet_side(nets, hi, xyz)
        dnl = gxl * nrm[:, 0] + gyl * nrm[:, 1] + gzl * nrm[:, 2]
        dnh = gxh * nrm[:, 0] + gyh * nrm[:, 1] + gzh * nrm[:, 2]
        jump = (Nl - Nh) * vs
        flux = (epsT[lo] * (pool["dlo"][idx] + dnl) - epsT[hi] * (pool["dhi"][idx] + dnh)) * fs
        keep = (pool["edge"][idx] > a.rim).to(f32)
        return jump, flux, keep

    def loss_fn(col, ci, fi, wi):
        reg = region_of(col)
        lap = pick(nets, reg, col)[4] * rs
        pde = (lap * lap).mean()
        xyz = cu_xyz[ci]
        cu = sum(((nets[r].jet(xyz)[0] + cu_res[ci]) * vs).pow(2).mean() for r in ((0, 1) if not a.single else (0,)))
        jf, ff, kf = iface_terms(face, fi)
        jw, fw, kw = iface_terms(wall, wi)
        jump = 0.5 * (jf.pow(2).mean() + jw.pow(2).mean())
        flux = 0.5 * ((ff.pow(2) * kf).sum() / kf.sum().clamp_min(1) + (fw.pow(2) * kw).sum() / kw.sum().clamp_min(1))
        total = a.w_pde * pde + a.w_cu * cu + a.w_jump * jump + a.w_flux * flux
        return total, pde, cu, jump, flux

    opt = torch.optim.Adam(params, lr=a.lr, fused=dev.type == "cuda")
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(a.lr_final / a.lr) ** (1 / max(a.steps, 1)))
    hist = {k: [] for k in ("step", "total", "pde", "cu", "jump", "flux")}
    t0 = time.time()
    for step in range(1, a.steps + 1):
        col = collocation()
        ci = torch.randint(0, len(cu_xyz), (2048,), device=dev, generator=gen)
        fi = torch.randint(0, len(face["xyz"]), (a.n,), device=dev, generator=gen)
        wi = torch.randint(0, nw, (a.n,), device=dev, generator=gen)
        out = loss_fn(col, ci, fi, wi)
        opt.zero_grad(set_to_none=True)
        out[0].backward()
        if a.clip > 0:
            torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step()
        sched.step()
        if step % a.log_every == 0 or step == 1 or step == a.steps:
            for k, v in zip(hist, (step,) + tuple(float(o) for o in out)):
                hist[k].append(v)
            if step % (20 * a.log_every) == 0 or step == 1:
                log(dict(step=step, **{k: hist[k][-1] for k in list(hist)[1:]}, s=round(time.time() - t0)))
    wall_s = time.time() - t0

    # -- evaluation --------------------------------------------------------------
    def chunked(fn, n, size=16384):
        outs = [fn(slice(i, i + size)) for i in range(0, n, size)]
        return [torch.cat([o[k] for o in outs]) for k in range(len(outs[0]))]

    def iface_eval(pool, with_net):
        n = len(pool["xyz"])
        if with_net:
            j, f, _ = chunked(lambda s: [t.detach() for t in iface_terms(pool, torch.arange(n, device=dev)[s])], n)
        else:
            lo, hi = pool["lo"], pool["hi"]
            f = (epsT[lo] * pool["dlo"] - epsT[hi] * pool["dhi"]) * fs
            j = torch.zeros_like(f)
        keep = pool["edge"] > a.rim
        # back to physical units: flux in eps_LAr V/mm, jump in V
        return dict(jump_rms=float((j / vs).pow(2).mean().sqrt()),
                    flux_rms=float((f[keep] / fs / P.EPS_LAR).pow(2).mean().sqrt()),
                    flux_rms_all=float((f / fs / P.EPS_LAR).pow(2).mean().sqrt()))

    summary = dict(single=a.single, steps=a.steps, hidden=a.hidden, layers=a.layers, kmax=a.kmax,
                   nfeat=int(enc.out_features), scale=a.scale, rim=a.rim, wall_s=wall_s,
                   nparam=int(sum(p.numel() for p in params)), basis_node_rms=fit.residual_rms,
                   basis_iterations=fit.iterations)
    torch.set_grad_enabled(False)
    summary["faces_basis"] = iface_eval(face, False)
    summary["walls_basis"] = iface_eval(wall, False)
    summary["faces"] = iface_eval(face, True)
    summary["walls"] = iface_eval(wall, True)
    with torch.no_grad():
        cuA = torch.cat([nets[0].jet(cu_xyz[i:i + 16384])[0] for i in range(0, len(cu_xyz), 16384)])
        cuB = torch.cat([nets[1].jet(cu_xyz[i:i + 16384])[0] for i in range(0, len(cu_xyz), 16384)])
    summary["copper"] = dict(basis=float(cu_res.double().pow(2).mean().sqrt()),
                             above_or_below_A=float((cuA + cu_res).double().pow(2).mean().sqrt()),
                             board_side_B=float((cuB + cu_res).double().pow(2).mean().sqrt()))
    # PDE residual over a fresh sample, per region
    col = collocation()
    reg = region_of(col)
    lap = torch.cat([pick(nets, reg[i:i + 8192], col[i:i + 8192])[4].detach() for i in range(0, len(col), 8192)])
    summary["pde_rms_scaled"] = {REGION[r]: float((lap[reg == r] * rs).double().pow(2).mean().sqrt()) for r in (0, 1, 2)}

    # probes against the finite-volume solution
    z = np.load(a.fv)
    meta = json.loads(str(z["meta"]))
    sol = fv.FVSolution("drift", "fr4", meta["theta"], meta["Lx"], meta["Lz"], meta["hx"], meta["hz"], z["y"],
                        torch.as_tensor(z["V"], device=dev, dtype=torch.float64), meta["iterations"],
                        meta["rel_residual"])
    vol = fv.FVVolume(sol, dtype=torch.float64)
    probes = probe_set()
    allp = np.vstack(list(probes.values()))
    vb = st.at(allp[:, 0], allp[:, 1], allp[:, 2])
    pt = torch.as_tensor(allp, device=dev, dtype=f32)
    with torch.no_grad():
        vn = pick(nets, region_of(pt), pt)[0].double().cpu().numpy()
    vf = vol.potential(torch.as_tensor(allp, device=dev, dtype=torch.float64)).cpu().numpy()
    summary["probes"] = {}
    i = 0
    for k, p in probes.items():
        s_ = slice(i, i + len(p))
        db, dn = vb[s_] - vf[s_], vb[s_] + vn[s_] - vf[s_]
        summary["probes"][k] = dict(basis=float(np.sqrt(np.mean(db ** 2))), full=float(np.sqrt(np.mean(dn ** 2))),
                                    network=float(np.sqrt(np.mean(vn[s_] ** 2))))
        i += len(p)
    print(json.dumps(summary, indent=1))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{f"hist_{k}": np.array(v) for k, v in hist.items()}, summary=json.dumps(summary),
             probes=allp, v_basis=vb, v_net=vn, v_fv=vf)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
