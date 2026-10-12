#!/usr/bin/env python3
"""Train and evaluate one 3D solve of crossed wire planes: the analytic basis
B_c, then B_c + sigma N.

    wrp3d.py CONFIG OUT.npz --model {crossed,full3d} --problem {drift,u,v,w}
             [--images N] [--steps S] [--device cuda:0]

CONFIG is a firep 2D drift config; U and V are put at their stereo angles
(ANGLES).  ``crossed`` is one uniform row of line charges per plane (with its
two dipoles); ``full3d`` adds the Bloch-modulated rows of firep.wires3d.  For a
weighting problem (``--problem u|v|w``) the sensing plane has an N-wire
supercell: wires m + jN share a right-hand side, and column 0 (wire 0 and its
images) is the weighting potential trained and reported.  The crossed model
for a weighting problem keeps, of the full basis, only the modes uniform
along each plane's wires (beta = 0); see the note.

The coefficients of B_c are fitted by least squares on wire surfaces, as in
scripts/../wire-response-from-data/scripts/wires3d_fr.py.  The network is
then trained on top with the same loss as firep's 2D training,

    L = w_pde <(p^2/V_ref lap(sigma N w))^2> + w_surf <((B_c + sigma N w - V)/V_ref)^2>,

with fresh bulk, near-wire and wire-surface samples every step, Adam, and an
exponentially decaying learning rate.  ``w(y) = 4t(1-t)`` (t the normalised
height) makes the correction vanish on both faces, so the faces stay exact.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ANGLES = {"u": -35.707, "v": 35.707}
KCUT, ORDER = 2.2, 3


def unit(a):
    return np.array([math.cos(a), -math.sin(a)]), np.array([math.sin(a), math.cos(a)])


class Encoding(nn.Module):
    """sin/cos(G . r) for a set of in-plane wavevectors G, the normalised
    height, and for each plane a decay 1/cosh(2 pi (y - y_P)/p).

    ``pad`` appends zero wavevectors (constant features) until the width is
    7 mod 8.  On the CPU, the compiled step's speed depends erratically on the
    first layer's input width (measured: 29 and 37 features 1.6 and 2.5
    times slower than 31 and 39), through the kernels the compiler and the
    math library choose; the padding avoids those widths at no cost."""

    def __init__(self, G, planes, yc, ys, pad=True):
        super().__init__()
        G = list(G)
        while pad and (2 * len(G) + len(planes) + 1) % 8 != 7:
            G.append(np.zeros(2))
        dt = torch.get_default_dtype()
        self.register_buffer("G", torch.tensor(np.asarray(G), dtype=dt))
        self.register_buffer("yp", torch.tensor([p.y for p in planes], dtype=dt))
        self.register_buffer("ky", torch.tensor([2 * math.pi / p.pitch for p in planes], dtype=dt))
        self.yc, self.ys = float(yc), float(ys)
        self.out_features = 2 * len(G) + len(planes) + 1

    def forward(self, xyz):
        ph = xyz[:, 0:1] * self.G[None, :, 0] + xyz[:, 2:3] * self.G[None, :, 1]
        y = xyz[:, 1:2]
        dec = 1.0 / torch.cosh(self.ky[None, :] * (y - self.yp[None, :]))
        return torch.cat((torch.sin(ph), torch.cos(ph), dec, (y - self.yc) / self.ys), 1)


class Correction(nn.Module):
    def __init__(self, enc, hidden, layers, omega0, scale, ylo, yhi):
        super().__init__()
        from firep.siren import Siren
        self.enc = enc
        self.net = Siren(enc.out_features, hidden, layers, omega0, omega0, final_init_scale=0.01)
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.ylo, self.yhi = float(ylo), float(yhi)

    def forward(self, xyz):
        t = (xyz[:, 1:2] - self.ylo) / (self.yhi - self.ylo)
        return self.scale * self.net(self.enc(xyz)) * (4.0 * t * (1.0 - t))

    def laplacian(self, xyz):
        """The Laplacian of :meth:`forward` in closed form, by propagating each
        unit's value, gradient (3 components) and Laplacian forward through the
        sine layers, as firep does in 2D.  Exact; no nested backward passes."""
        e = self.enc
        G = e.G                                       # (nG, 2): (k_x, k_z)
        ph = xyz[:, 0:1] * G[None, :, 0] + xyz[:, 2:3] * G[None, :, 1]
        sn, cs = torch.sin(ph), torch.cos(ph)
        g2 = (G * G).sum(1)[None, :]
        u = e.ky[None, :] * (xyz[:, 1:2] - e.yp[None, :])
        sech, tanh = 1.0 / torch.cosh(u), torch.tanh(u)
        ky = e.ky[None, :]
        n = len(xyz)
        zG, zP = torch.zeros_like(sn), torch.zeros_like(sech)
        one = torch.ones((n, 1), dtype=xyz.dtype, device=xyz.device)
        h = torch.cat((sn, cs, sech, (xyz[:, 1:2] - e.yc) / e.ys), 1)
        gx = torch.cat((cs * G[None, :, 0], -sn * G[None, :, 0], zP, 0 * one), 1)
        gz = torch.cat((cs * G[None, :, 1], -sn * G[None, :, 1], zP, 0 * one), 1)
        gy = torch.cat((zG, zG, -ky * sech * tanh, one / e.ys), 1)
        lp = torch.cat((-g2 * sn, -g2 * cs, ky * ky * sech * (1.0 - 2.0 * sech * sech), 0 * one), 1)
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
        N = h @ W + self.net.head.bias
        Ny, lN = gy @ W, lp @ W
        H = self.yhi - self.ylo
        t = (xyz[:, 1:2] - self.ylo) / H
        env, denv, d2env = 4 * t * (1 - t), 4 * (1 - 2 * t) / H, -8.0 / H ** 2
        return self.scale * (env * lN + 2 * denv * Ny + d2env * N)


def build(a):
    from firep import config as C, crossed as X, wires3d as W
    cfg = C.load_with_overrides(a.config, ())
    planes = X.planes_from_config(cfg, angles=ANGLES)
    faces = X.faces_from_config(cfg)
    if a.problem == "drift":
        prob = W.Problem("drift")
    else:
        prob = W.Problem("weighting", a.problem, a.images)
    full = W.Wires3D.for_problem(planes, faces, prob, KCUT, ORDER, device=a.device)
    modes = [m.cpu().numpy() for m in full.modes]
    if a.model == "crossed":
        if prob.kind == "drift":
            modes = [np.zeros((0, 2)) for _ in modes]
        else:
            modes = [m[np.abs(m[:, 1]) < 1e-9] for m in modes]
    model = W.Wires3D(planes, faces[0], faces[1], faces[2], faces[3], modes, prob,
                      device=a.device)
    p = next(q.pitch for q in planes if q.name == "w")
    if prob.kind == "drift":
        region = dict(angle=0.0, u=(-40.0, 40.0), v=(-40.0, 40.0))
        train_region = dict(angle=0.0, u=(-20.0, 20.0), v=(-20.0, 20.0))
    else:
        ang = ANGLES.get(a.problem, 0.0)
        region = dict(angle=ang, u=(-a.images * p, a.images * p), v=(-75.0, 75.0))
        train_region = dict(angle=ang, u=(-0.5 * a.images * p, 0.5 * a.images * p),
                            v=(-40.0, 40.0))
    return cfg, planes, faces, prob, model, region, train_region


class Sampler3D:
    """Every point the training draws, made with torch on one device.

    Bulk points are uniform in a box over a rectangle of the (x, z) plane;
    near-wire points lie in log-radial annuli about the wires under it;
    surface points lie on the wire surfaces.  The rectangle is given in the
    frame of a plane at ``region["angle"]`` (``u`` across, ``v`` along).
    Nothing here depends on the device, which is that of ``device``.
    """

    def __init__(self, model, region, device, seed, dtype=torch.float64,
                 factor=20.0, margin=1e-3):
        self.dev, self.dt = torch.device(device), dtype
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))
        self.ylo, self.yhi = float(model.ylo), float(model.yhi)
        self.factor, self.margin = float(factor), float(margin)

        def t(v):
            return torch.tensor(v, device=self.dev, dtype=self.dt)

        pl = model.planes
        self.cos, self.sin = t([math.cos(p.a) for p in pl]), t([math.sin(p.a) for p in pl])
        self.off, self.pitch = t([p.offset for p in pl]), t([p.pitch for p in pl])
        self.yp, self.rad = t([p.y for p in pl]), t([p.radius for p in pl])
        self.pot = t([p.potential for p in pl])
        self.npl = len(pl)
        ang = math.radians(region.get("angle", 0.0))
        self.n0 = t([math.cos(ang), -math.sin(ang)])
        self.d0 = t([math.sin(ang), math.cos(ang)])
        self.u, self.v = region["u"], region["v"]
        self.kind = model.problem.kind
        if self.kind == "weighting":
            self.sense = next(i for i, p in enumerate(pl) if p.name == model.problem.sense)
            self.images = model.problem.images

    def _uni(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, device=self.dev, dtype=self.dt, generator=self.gen)

    def _xz(self, n):
        uu, vv = self._uni(n, *self.u), self._uni(n, *self.v)
        return uu[:, None] * self.n0[None] + vv[:, None] * self.d0[None]

    def gap(self, xyz):
        """Distance to the nearest wire surface (any plane)."""
        xi = xyz[:, 0:1] * self.cos - xyz[:, 2:3] * self.sin - self.off
        xi = xi - self.pitch * torch.round(xi / self.pitch)
        d = torch.hypot(xi, xyz[:, 1:2] - self.yp) - self.rad
        return d.min(dim=1).values

    def _around(self, n, radius_fn, which=None):
        """Points at distance radius_fn(which) from the wire axes under the
        rectangle; returns points, plane index and wire index."""
        if which is None:
            which = torch.randint(0, self.npl, (n,), device=self.dev, generator=self.gen)
        xz = self._xz(len(which))
        c, s_ = self.cos[which], self.sin[which]
        # pitch direction n = (cos a, -sin a), wire direction d = (sin a, cos a)
        xi = xz[:, 0] * c - xz[:, 1] * s_ - self.off[which]
        j = torch.round(xi / self.pitch[which])
        tt = xz[:, 0] * s_ + xz[:, 1] * c
        r = radius_fn(which)
        th = self._uni(len(which), 0.0, 2 * math.pi)
        xi_s = j * self.pitch[which] + r * torch.cos(th) + self.off[which]
        y = self.yp[which] + r * torch.sin(th)
        x = xi_s * c + tt * s_
        z = -xi_s * s_ + tt * c
        return torch.stack((x, y, z), 1), which, j.long()

    def bulk(self, n):
        out = torch.empty((0, 3), device=self.dev, dtype=self.dt)
        while len(out) < n:
            m = int(1.05 * (n - len(out))) + 16
            xz = self._xz(m)
            pts = torch.stack((xz[:, 0], self._uni(m, self.ylo, self.yhi), xz[:, 1]), 1)
            out = torch.cat((out, pts[self.gap(pts) > self.margin]))
        return out[:n]

    def near(self, n):
        lo = 1.0 + self.margin
        pts, _, _ = self._around(
            n, lambda w: self.rad[w] * lo * (self.factor / lo) ** self._uni(len(w), 0.0, 1.0))
        keep = (pts[:, 1] > self.ylo) & (pts[:, 1] < self.yhi)
        pts = pts[keep]
        return pts[self.gap(pts) > self.margin]

    def collocation(self, n_bulk, n_near):
        """Exactly n_bulk + n_near points and their weights, with no host-device
        synchronisation: instead of rejecting the (rare) bulk points that fall
        inside a wire, give them weight 0.  Near-wire points lie outside every
        wire by construction (annuli of 20 radii, well inside a pitch)."""
        xz = self._xz(n_bulk)
        bulk = torch.stack((xz[:, 0], self._uni(n_bulk, self.ylo, self.yhi), xz[:, 1]), 1)
        lo = 1.0 + self.margin
        near, _, _ = self._around(
            n_near, lambda w: self.rad[w] * lo * (self.factor / lo) ** self._uni(len(w), 0.0, 1.0))
        wt = torch.cat(((self.gap(bulk) > self.margin).to(self.dt),
                        torch.ones(n_near, device=self.dev, dtype=self.dt)))
        return torch.cat((bulk, near)), wt

    def surface(self, n_per):
        which = torch.arange(self.npl, device=self.dev).repeat_interleave(n_per)
        return self._around(len(which), lambda w: self.rad[w], which)

    def targets(self, which, wire):
        """Column-0 right-hand side: the conductor potential (drift), or 1 on
        wire 0 of the sensing plane and its images (weighting)."""
        if self.kind == "drift":
            return self.pot[which]
        hit = (which == self.sense) & (torch.remainder(wire, self.images) == 0)
        return hit.to(self.dt)


def per_plane(err, which, planes):
    out = {}
    for i, p in enumerate(planes):
        e = err[which == i]
        out[p.name] = dict(rms=float(np.sqrt(np.mean(e ** 2))), max=float(np.abs(e).max()))
    out["all"] = dict(rms=float(np.sqrt(np.mean(err ** 2))), max=float(np.abs(err).max()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--model", choices=["crossed", "full3d"], required=True)
    ap.add_argument("--problem", choices=["drift", "u", "v", "w"], required=True)
    ap.add_argument("--images", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-final", type=float, default=1e-5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--omega0", type=float, default=30.0)
    ap.add_argument("--harmonics", type=int, default=4)
    ap.add_argument("--n-bulk", type=int, default=4096)
    ap.add_argument("--n-near", type=int, default=4096)
    ap.add_argument("--n-surface", type=int, default=256, help="per plane per step")
    ap.add_argument("--pool", type=int, default=40000, help="surface pool per plane")
    ap.add_argument("--w-pde", type=float, default=1.0)
    ap.add_argument("--w-surface", type=float, default=10.0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20261012)
    ap.add_argument("--no-compile", action="store_true",
                    help="do not compile the loss (torch.compile fuses its many small kernels)")
    ap.add_argument("--precision", choices=["float32", "float64"], default="float32",
                    help="of the network; B_c and its residual targets stay float64")
    a = ap.parse_args()

    torch.set_default_dtype(torch.float64)
    torch.manual_seed(a.seed)
    from firep.siren import laplacian
    from firep import wires3d as W
    t0 = time.time()
    cfg, planes, faces, prob, model, region, treg = build(a)
    n_fit = max(3000, model.ncols) if prob.kind == "drift" else max(16000, 2 * model.ncols)
    model.fit(n_per=n_fit, region=region)
    t_fit = time.time() - t0
    print(f"{a.model} {a.problem}: {model.describe()}; fit {t_fit:.1f}s", flush=True)

    pots = [faces[2], faces[3]] + ([p.potential for p in planes] if prob.kind == "drift" else [0.0, 1.0])
    vref = max(pots) - min(pots)
    pitch = min(p.pitch for p in planes)
    dev = a.device

    @torch.no_grad()
    def bc_col0(pts):
        return torch.cat([model._phi(pts[i:i + 1024])[:, 0] for i in range(0, len(pts), 1024)])

    # Evaluation set (fresh) and training pool of wire-surface points, with B_c.
    smp = Sampler3D(model, treg, dev, a.seed)
    ev_pts, ev_which, ev_wire = Sampler3D(model, treg, dev, a.seed + 1).surface(4000)
    err_b_t = bc_col0(ev_pts) - smp.targets(ev_which, ev_wire)
    pool_pts, pool_which, pool_wire = smp.surface(a.pool)
    pool_res = smp.targets(pool_which, pool_wire) - bc_col0(pool_pts)
    ev_which = ev_which.cpu().numpy()
    err_b = err_b_t.cpu().numpy()
    basis = per_plane(err_b, ev_which, planes)
    print("B_c surface rms:", {k: f"{v['rms']:.3g}" for k, v in basis.items()}, flush=True)

    # The network: plane-lattice harmonics, and for a weighting solve the
    # supercell harmonics across the sensing plane.
    gs = W.reciprocal_vectors(planes)
    G = [h * g for g in gs for h in range(1, a.harmonics + 1)]
    if prob.kind == "weighting":
        s = next(p for p in planes if p.name == prob.sense)
        n_s, _ = unit(s.a)
        G += [h * 2 * math.pi / (a.images * s.pitch) * n_s for h in range(1, a.harmonics + 1)]
    enc = Encoding(G, planes, 0.5 * (faces[0] + faces[1]), 0.5 * (faces[1] - faces[0]))
    scale = min(max(10.0 * basis["all"]["rms"], 1e-4 * vref), vref)
    ndt = {"float32": torch.float32, "float64": torch.float64}[a.precision]
    corr = Correction(enc, a.hidden, a.layers, a.omega0, scale, faces[0], faces[1]).to(dev, ndt)
    npl = len(planes)
    pool_pts, pool_res = pool_pts.to(ndt), pool_res.to(ndt)
    smp = Sampler3D(model, treg, dev, a.seed + 3, dtype=ndt)   # training draws

    opt = torch.optim.Adam(corr.parameters(), lr=a.lr, fused=str(dev).startswith("cuda"))
    res_scale = pitch ** 2 / vref

    def loss_fn(col, wt, sp, sr):
        lap = corr.laplacian(col)[:, 0] * res_scale
        pde = (wt * lap * lap).sum() / wt.sum()
        surf = ((corr(sp)[:, 0] - sr) / vref).pow(2).mean()
        return a.w_pde * pde + a.w_surface * surf, pde, surf

    lossf = loss_fn if a.no_compile else torch.compile(loss_fn)
    gamma = (a.lr_final / a.lr) ** (1.0 / max(a.steps, 1))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
    hist = {k: [] for k in ("step", "total", "pde", "surface", "rms_surface_v")}
    t1 = time.time()
    warm, t_warm = min(20, a.steps), None
    for step in range(1, a.steps + 1):
        if step == warm + 1:
            if str(dev).startswith("cuda"):
                torch.cuda.synchronize(dev)
            t_warm = time.time()
        col, wt = smp.collocation(a.n_bulk, a.n_near)
        idx = torch.randint(0, len(pool_pts), (npl * a.n_surface,), device=dev, generator=smp.gen)
        loss, pde, surf = lossf(col, wt, pool_pts[idx], pool_res[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % a.log_every == 0 or step == 1 or step == a.steps:
            for k, v in (("step", step), ("total", float(loss)), ("pde", float(pde)),
                         ("surface", float(surf)), ("rms_surface_v", float(surf.sqrt()) * vref)):
                hist[k].append(v)
            if step % (20 * a.log_every) == 0 or step == 1:
                print(f"step {step:6d} loss {float(loss):.4e} pde {float(pde):.3e} "
                      f"surf {float(surf):.3e} | wire {float(surf.sqrt()) * vref:.4g} "
                      f"{time.time() - t1:.0f}s", flush=True)
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize(dev)
    wall = time.time() - t1
    step_ms = 1e3 * (time.time() - t_warm) / (a.steps - warm) if t_warm else float("nan")
    warm_s = (t_warm - t1) if t_warm else wall

    corr.eval()
    with torch.no_grad():
        ev_net = torch.cat([corr(ev_pts[s:s + 8192].to(ndt))[:, 0] for s in range(0, len(ev_pts), 8192)]).double().cpu().numpy()
    err_f = err_b + ev_net
    full = per_plane(err_f, ev_which, planes)
    esmp = Sampler3D(model, treg, dev, a.seed + 2, dtype=ndt)
    col = torch.cat((esmp.bulk(50000), esmp.near(50000)))
    laps, nets = [], []
    for s in range(0, len(col), 8192):
        laps.append(corr.laplacian(col[s:s + 8192])[:, 0].detach().double().cpu().numpy())
        with torch.no_grad():
            nets.append(corr(col[s:s + 8192])[:, 0].double().cpu().numpy())
    lap, net = np.concatenate(laps), np.concatenate(nets)
    wires = {k: dict(basis=basis[k], full=full[k]) for k in basis}
    summary = dict(config=a.config, precision=a.precision, compiled=not a.no_compile, model=a.model, problem=a.problem, kind=prob.kind,
                   images=a.images if prob.kind == "weighting" else None,
                   ncols=int(model.ncols), describe=model.describe(), fit_s=t_fit,
                   steps=a.steps, hidden=a.hidden, layers=a.layers, wall_s=wall,
                   step_ms=step_ms, warmup_s=warm_s,
                   nparam=int(sum(p.numel() for p in corr.net.parameters())),
                   output_scale=scale, span=vref, wires=wires,
                   faces=dict(mesh=dict(basis=dict(rms=0.0, max=0.0), full=dict(rms=0.0, max=0.0)),
                              cathode=dict(basis=dict(rms=0.0, max=0.0), full=dict(rms=0.0, max=0.0))),
                   pde=dict(rms=float(np.sqrt(np.mean(lap ** 2))), max=float(np.abs(lap).max()),
                            rms_scaled=float(np.sqrt(np.mean(lap ** 2)) * res_scale)),
                   network=dict(rms=float(np.sqrt(np.mean(net ** 2))), max=float(np.abs(net).max())))
    print(json.dumps(summary, indent=1))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ev_which=ev_which, err_basis=err_b, err_full=err_f,
             **{f"hist_{k}": np.array(v) for k, v in hist.items()},
             summary=json.dumps(summary))
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
