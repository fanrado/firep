#!/usr/bin/env python3
"""Train a SIREN correction on top of a saved spectral solution (B_c) and
measure what it changes.

    train_siren.py SOLUTION.npz OUT.npz [--steps 20000] [--hidden 128]
                   [--layers 4] [--device cuda:0]

The potential is ``B_c + sigma N w(y)``: ``B_c`` the fitted single layers
(solve.py), ``N`` a SIREN, ``w = 4 t (1 - t)`` with ``t`` the normalised
height (so both faces stay exact) and ``sigma`` ten times the RMS copper error
of ``B_c``.  The input features are ``sin`` and ``cos`` of the cell's
reciprocal-lattice vectors up to ``--kmax`` (so the network is exactly
periodic on the cell), the normalised height, and for each layer
``1/cosh(2 pi (y - y_l)/p)``.  The loss is firep's,

    L = w_pde <(p^2/V_ref lap(sigma N w))^2> + w_wire <((B_c + sigma N w - V)/V_ref)^2>,

with fresh points every step: uniform in the cell over the full height,
uniform near the anode, log-radial about the copper edges, and copper nodes
(where ``B_c - V`` is known).  Adam with an exponentially decaying learning
rate; the loss is compiled and the optimiser fused on a GPU.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdvd as P  # noqa: E402
import solve as SV  # noqa: E402


class Encoding(nn.Module):
    def __init__(self, G, ys, pitch, yc, yr):
        super().__init__()
        dt = torch.get_default_dtype()
        self.register_buffer("G", torch.as_tensor(np.asarray(G), dtype=dt))
        self.register_buffer("yp", torch.as_tensor(ys, dtype=dt))
        self.ky = 2 * math.pi / pitch
        self.yc, self.yr = float(yc), float(yr)
        self.out_features = 2 * len(G) + len(ys) + 1

    def forward(self, xyz):
        ph = xyz[:, 0:1] * self.G[None, :, 0] + xyz[:, 2:3] * self.G[None, :, 1]
        dec = 1.0 / torch.cosh(self.ky * (xyz[:, 1:2] - self.yp[None, :]))
        return torch.cat((torch.sin(ph), torch.cos(ph), dec, (xyz[:, 1:2] - self.yc) / self.yr), 1)


class Correction(nn.Module):
    def __init__(self, enc, hidden, layers, omega, scale, ylo, yhi):
        super().__init__()
        from firep.siren import Siren
        self.enc = enc
        self.net = Siren(enc.out_features, hidden, layers, omega, omega, final_init_scale=0.01)
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.ylo, self.yhi = float(ylo), float(yhi)

    def forward(self, xyz):
        t = (xyz[:, 1:2] - self.ylo) / (self.yhi - self.ylo)
        return self.scale * self.net(self.enc(xyz)) * (4.0 * t * (1.0 - t))

    def laplacian(self, xyz):
        """The Laplacian of :meth:`forward`, propagated forward through the
        sine layers (value, three gradient components, Laplacian per unit)."""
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
        N = h @ W + self.net.head.bias
        Ny, lN = gy @ W, lp @ W
        H = self.yhi - self.ylo
        t = (xyz[:, 1:2] - self.ylo) / H
        env, denv, d2env = 4 * t * (1 - t), 4 * (1 - 2 * t) / H, -8.0 / H ** 2
        return self.scale * (env * lN + 2 * denv * Ny + d2env * N)


def lattice_vectors(cell, kmax, two_d):
    """Reciprocal-lattice vectors of the cell with |G| <= kmax (one of each
    +-pair, G != 0)."""
    b = 2 * math.pi * cell.Binv
    out = []
    M = int(math.ceil(kmax / np.linalg.norm(b[0]))) + 1
    Nn = 0 if two_d else int(math.ceil(kmax / np.linalg.norm(b[1]))) + 1
    for m in range(-M, M + 1):
        for nn_ in range(-Nn, Nn + 1):
            if (m, nn_) <= (0, 0) and not (m == 0 and nn_ == 0):
                if (m < 0) or (m == 0 and nn_ < 0):
                    continue
            if m == 0 and nn_ == 0:
                continue
            g = m * b[0] + nn_ * b[1]
            if np.linalg.norm(g) <= kmax:
                out.append(g)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solution")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--omega", type=float, default=30.0)
    ap.add_argument("--kmax", type=float, default=2 * math.pi / 1.5, help="1/mm, largest feature wavevector")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-final", type=float, default=1e-5)
    ap.add_argument("--n-bulk", type=int, default=4096)
    ap.add_argument("--n-near", type=int, default=4096)
    ap.add_argument("--n-wire", type=int, default=2048)
    ap.add_argument("--w-pde", type=float, default=1.0)
    ap.add_argument("--w-wire", type=float, default=10.0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--precision", default="float32", choices=["float32", "float64"])
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20261013)
    ap.add_argument("--no-basis", action="store_true",
                    help="drop B_c (keep only the linear ramp): the network alone")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(a.seed)
    st, meta = SV.load(a.solution, a.device)
    if a.no_basis:
        st.u = [torch.zeros_like(u) for u in st.u]
        st._spec = None
    dev = st.dev
    ndt = torch.float32 if a.precision == "float32" else torch.float64
    two_d = st.cell.n2 == 1
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    # copper nodes and B_c's error there (the targets: sigma N w = -(B_c - V))
    res = st.residuals()
    xs, ys_, zs, rs, lab = [], [], [], [], []
    for li, (sh, L, r) in enumerate(zip(st.sheets, st.layers, res)):
        m = sh.rows.cpu().numpy()
        xs.append(st.x[m]), zs.append(st.z[m]), ys_.append(np.full(m.sum(), L.y))
        rs.append(r.cpu().numpy()[m]), lab.append(np.full(m.sum(), li))
    node_xyz = torch.as_tensor(np.column_stack((np.concatenate(xs), np.concatenate(ys_), np.concatenate(zs))),
                               device=dev, dtype=ndt)
    node_res = torch.as_tensor(np.concatenate(rs), device=dev, dtype=ndt)
    node_lab = np.concatenate(lab)
    bc_rms = float(node_res.double().pow(2).mean().sqrt())
    vals = [L.voltage(np.zeros(1), np.zeros(1))[0] for L in st.layers]
    span = (max([st.v_lo, st.v_hi] + [p.potential for p in P.PLANES]) -
            min([st.v_lo, st.v_hi] + [p.potential for p in P.PLANES])) if meta["problem"] == "drift" else 1.0
    pitch = min(p.pitch for p in P.PLANES if p.pitch)
    # edge nodes for near sampling: copper nodes within one grid spacing of an edge
    edge = []
    for L in st.layers:
        sd = L.sdf(st.x, st.z)
        m = np.abs(sd) < st.h
        edge.append(np.column_stack((st.x[m], np.full(m.sum(), L.y), st.z[m])))
    edge = torch.as_tensor(np.vstack(edge), device=dev, dtype=ndt)

    G = lattice_vectors(st.cell, a.kmax, two_d)
    enc = Encoding(G, [L.y for L in st.layers], pitch, 0.5 * (st.y_lo + st.y_hi), 0.5 * (st.y_hi - st.y_lo))
    scale = min(max(10 * bc_rms, 1e-4 * span), span)
    corr = Correction(enc, a.hidden, a.layers, a.omega, scale, st.y_lo, st.y_hi).to(dev, ndt)
    E = torch.as_tensor(st.cell.E, device=dev, dtype=ndt)

    def uni(n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, device=dev, dtype=ndt, generator=gen)

    def transverse(n):
        s, t = uni(n, 0, 1), (uni(n, 0, 1) if not two_d else torch.zeros(n, device=dev, dtype=ndt))
        return s[:, None] * E[0] + t[:, None] * E[1]

    def collocation():
        nb = a.n_bulk
        xz = transverse(nb)
        yb = torch.cat((uni(nb // 2, st.y_lo, st.y_hi), uni(nb - nb // 2, st.y_lo, 30.0)))
        bulk = torch.stack((xz[:, 0], yb, xz[:, 1]), 1)
        k = torch.randint(0, len(edge), (a.n_near,), device=dev, generator=gen)
        rho = st.h * 0.5 * (4.0 / (st.h * 0.5)) ** uni(a.n_near, 0, 1)
        phi = uni(a.n_near, 0, 2 * math.pi)
        dirn = uni(a.n_near, 0, 2 * math.pi)
        tr = rho * torch.cos(phi)
        near = edge[k] + torch.stack((tr * torch.cos(dirn), rho * torch.sin(phi),
                                      tr * torch.sin(dirn) * (0.0 if two_d else 1.0)), 1)
        return torch.cat((bulk, near))

    res_scale = pitch ** 2 / span

    def loss_fn(col, wn, rn):
        lap = corr.laplacian(col)[:, 0] * res_scale
        pde = (lap * lap).mean()
        wire = ((corr(wn)[:, 0] + rn) / span).pow(2).mean()
        return a.w_pde * pde + a.w_wire * wire, pde, wire

    lossf = loss_fn if a.no_compile else torch.compile(loss_fn)
    opt = torch.optim.Adam(corr.parameters(), lr=a.lr, fused=str(dev).startswith("cuda"))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(a.lr_final / a.lr) ** (1 / max(a.steps, 1)))
    hist = {k: [] for k in ("step", "total", "pde", "wire", "rms_wire")}
    t0 = time.time()
    for step in range(1, a.steps + 1):
        col = collocation()
        idx = torch.randint(0, len(node_xyz), (a.n_wire,), device=dev, generator=gen)
        loss, pde, wire = lossf(col, node_xyz[idx], node_res[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % a.log_every == 0 or step == 1 or step == a.steps:
            for k, v in (("step", step), ("total", float(loss)), ("pde", float(pde)), ("wire", float(wire)),
                         ("rms_wire", float(wire.sqrt()) * span)):
                hist[k].append(v)
            if step % (20 * a.log_every) == 0 or step == 1:
                print(f"step {step:6d} loss {float(loss):.3e} pde {float(pde):.2e} wire rms {float(wire.sqrt()) * span:.4g}"
                      f" {time.time() - t0:.0f}s", flush=True)
    wall = time.time() - t0

    # after: copper nodes (all), interior nodes, off-grid sample, Laplacian, network size
    corr.eval()
    with torch.no_grad():
        net = torch.cat([corr(node_xyz[i:i + 65536])[:, 0] for i in range(0, len(node_xyz), 65536)]).double()
    full = node_res.double() + net
    sd_all = []
    for li, L in enumerate(st.layers):
        m = node_lab == li
        sd_all.append(L.sdf(node_xyz[m, 0].cpu().numpy(), node_xyz[m, 2].cpu().numpy()))
    interior = torch.as_tensor(np.concatenate(sd_all) < -2 * st.h, device=dev)
    ecol = collocation()
    with torch.no_grad():
        pass
    lap = torch.cat([corr.laplacian(ecol[i:i + 8192])[:, 0].detach() for i in range(0, len(ecol), 8192)]).double()
    with torch.no_grad():
        nb = corr(ecol)[:, 0].double()
    summary = dict(meta={k: v for k, v in meta.items() if k not in ("history", "errors")}, basis_used=not a.no_basis,
                   steps=a.steps, hidden=a.hidden, layers=a.layers, kmax=a.kmax, nfeat=int(enc.out_features),
                   nparam=int(sum(p.numel() for p in corr.net.parameters())), wall_s=wall, span=span,
                   output_scale=scale,
                   basis=dict(node_rms=bc_rms, interior_rms=float(node_res.double()[interior].pow(2).mean().sqrt())),
                   full=dict(node_rms=float(full.pow(2).mean().sqrt()),
                             interior_rms=float(full[interior].pow(2).mean().sqrt())),
                   pde=dict(rms_scaled=float(lap.pow(2).mean().sqrt()) * res_scale),
                   network=dict(rms=float(nb.pow(2).mean().sqrt()), max=float(nb.abs().max())))
    print(json.dumps(summary, indent=1))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{f"hist_{k}": np.array(v) for k, v in hist.items()}, summary=json.dumps(summary))
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
