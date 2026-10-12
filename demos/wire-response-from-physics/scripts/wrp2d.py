#!/usr/bin/env python3
"""Train and evaluate one 2D solve: the analytic basis B_c, then B_c + sigma N.

    wrp2d.py CONFIG OUT.npz [--slice M,Z] [--wires N] [--sense u|v|w]
                            [--set KEY=VALUE ...]

CONFIG is a firep 2D drift or weighting config.  ``--slice M,Z`` turns the
aligned cell into the phase slice at height Z (mm) along W wire M: U and V
are shifted to where their wires sit relative to that point in the crossed
geometry (stereo angles in ANGLES), W and G stay put.  ``--wires N`` resizes
a weighting cell to N wires per plane (N odd, the sensing wire central).

The run is firep's ordinary training (firep.train.train: least-squares fit of
B_c to the wire potentials, then Adam on the network).  Afterwards the
script measures, on fresh samples and with B_c alone and with the network:

* the potential error on every wire surface (``--ntheta`` angles per wire);
* the error on the two faces;
* the Laplacian of the network part on fresh collocation points (B_c is
  harmonic identically);
* the RMS size of the network's contribution.

It writes OUT.npz (arrays, the training history and a JSON summary), OUT.json
(the summary) and OUT.pt (the checkpoint).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from firep import config as C, train as T
from firep.geometry import Sampler

ANGLES = {"u": -35.707, "v": 35.707}


def use_activation(name):
    """Replace firep's SIREN by an MLP of the same shape with another
    activation (same encoding, read-out and output scale).  Its Laplacian is
    then taken by automatic differentiation."""
    from torch import nn
    import firep.siren as S
    act = {"tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU}[name]

    class MLP(nn.Module):
        def __init__(self, in_features, hidden, layers, omega0, omega_hidden,
                     out_features=1, final_init_scale=1.0):
            super().__init__()
            mods, n = [], in_features
            for _ in range(layers):
                lin = nn.Linear(n, hidden)
                nn.init.xavier_uniform_(lin.weight)
                nn.init.zeros_(lin.bias)
                mods += [lin, act()]
                n = hidden
            self.body = nn.Sequential(*mods)
            self.head = nn.Linear(hidden, out_features)
            with torch.no_grad():
                nn.init.xavier_uniform_(self.head.weight)
                self.head.weight.mul_(final_init_scale)
                self.head.bias.zero_()

        def forward(self, x):
            return self.head(self.body(x))

    S.Siren = MLP


def slice_offsets(pitch, m, z):
    """U and V offsets of the phase slice at height z along W wire m."""
    out = {}
    for name, ang in ANGLES.items():
        a = math.radians(ang)
        xi = m * pitch * math.cos(a) - z * math.sin(a)
        off = m * pitch - xi
        out[name] = (off + 0.5 * pitch) % pitch - 0.5 * pitch
    return out


@torch.no_grad()
def evaluate(fn, xy, device, dtype, block=65536):
    out = []
    for s in range(0, len(xy), block):
        p = torch.as_tensor(xy[s:s + block], device=device, dtype=dtype)
        out.append(fn(p)[:, 0].double().cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


ACT = "sine"


def measure(cfg, geom, model, ntheta, nface, ncol, seed):
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    th = 2 * np.pi * (np.arange(ntheta) + 0.5) / ntheta
    planes = {}
    err_b, err_f = [], []
    for c in geom.conductors:
        xy = np.column_stack((c.x + c.radius * np.cos(th), c.y + c.radius * np.sin(th)))
        eb = evaluate(model.baseline, xy, dev, dt) - c.potential
        ef = evaluate(model, xy, dev, dt) - c.potential
        err_b.append(eb)
        err_f.append(ef)
        planes.setdefault(c.electrode, []).append(len(err_b) - 1)
    err_b, err_f = np.array(err_b), np.array(err_f)

    def stats(e):
        return dict(rms=float(np.sqrt(np.mean(e ** 2))), max=float(np.abs(e).max()))

    wires = {name: dict(basis=stats(err_b[idx]), full=stats(err_f[idx]))
             for name, idx in planes.items()}
    wires["all"] = dict(basis=stats(err_b), full=stats(err_f))

    rng = np.random.default_rng(seed)
    faces = {}
    for key, y, target in (("mesh", geom.ylo, geom.v_ground),
                           ("cathode", geom.yhi, geom.v_cathode)):
        xy = np.column_stack((rng.uniform(geom.xlo, geom.xhi, nface), np.full(nface, y)))
        faces[key] = dict(basis=stats(evaluate(model.baseline, xy, dev, dt) - target),
                          full=stats(evaluate(model, xy, dev, dt) - target))
    # Fresh collocation, half uniform, half in log-radial annuli about the wires.
    smp = Sampler(geom, seed + 7, cfg.sampling.near_factor)
    col = np.vstack((smp.bulk(ncol // 2), smp.near(ncol // 2)))
    laps, nets = [], []
    for s in range(0, len(col), 8192):
        p = torch.as_tensor(col[s:s + 8192], device=dev, dtype=dt)
        if ACT == "sine":
            lap = model.network_laplacian(p)
        else:
            from firep.siren import laplacian
            lap = laplacian(model.network_part, p, create_graph=False)
        laps.append(lap[:, 0].detach().double().cpu().numpy())
        with torch.no_grad():
            nets.append(model.network_part(p)[:, 0].double().cpu().numpy())
    lap, net = np.concatenate(laps), np.concatenate(nets)
    pitch = min(e.lattice.pitch for e in cfg.electrodes)
    pde = dict(rms=float(np.sqrt(np.mean(lap ** 2))), max=float(np.abs(lap).max()),
               rms_scaled=float(np.sqrt(np.mean(lap ** 2)) * pitch ** 2 / geom.potential_span))
    network = dict(rms=float(np.sqrt(np.mean(net ** 2))), max=float(np.abs(net).max()))
    return dict(wires=wires, faces=faces, pde=pde, network=network), err_b, err_f, th


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--slice", default=None, help="M,Z: phase slice on W wire M at height Z mm")
    ap.add_argument("--wires", type=int, default=None, help="weighting cell size (odd)")
    ap.add_argument("--sense", default=None, help="weighting: sensing plane")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    ap.add_argument("--ntheta", type=int, default=1024)
    ap.add_argument("--nface", type=int, default=8192)
    ap.add_argument("--ncol", type=int, default=200000)
    ap.add_argument("--activation", default="sine", choices=["sine", "tanh", "silu", "gelu"])
    a = ap.parse_args()
    global ACT
    ACT = a.activation
    if ACT != "sine":
        use_activation(ACT)
        a.sets.append("train.laplacian=autograd")

    cfg = C.load_with_overrides(a.config, tuple(a.sets))
    pitch = cfg.electrodes[0].lattice.pitch
    meta = dict(config=a.config, sets=a.sets, kind=cfg.problem.kind, activation=ACT)
    if a.sense:
        cfg.problem.weighting.electrode = a.sense
    if cfg.problem.kind == "weighting":
        meta["sense"] = cfg.problem.weighting.electrode
    if a.wires:
        if a.wires % 2 == 0:
            raise SystemExit("--wires must be odd")
        for e in cfg.electrodes:
            e.lattice.count = a.wires
        half = 0.5 * a.wires * pitch
        cfg.domain.bounds.x = [-half, half]
        meta["wires"] = a.wires
    if a.slice:
        m, z = (float(s) for s in a.slice.split(","))
        offs = slice_offsets(pitch, m, z)
        for name, off in offs.items():
            cfg.electrode(name).lattice.offset = off
        meta.update(slice_m=m, slice_z=z, offsets=offs)

    log = []
    t0 = time.time()
    model, geom, hist, sol = T.train(cfg, on_log=lambda s: (print(s, flush=True), log.append(s)))
    wall = time.time() - t0
    model.eval()
    nparam = sum(p.numel() for p in model.net.parameters())
    res, err_b, err_f, th = measure(cfg, geom, model, a.ntheta, a.nface, a.ncol, cfg.sampling.seed + 101)
    summary = dict(meta, steps=cfg.train.steps, hidden=cfg.model.hidden, layers=cfg.model.layers,
                   precision=cfg.train.precision, nparam=int(nparam), wall_s=wall,
                   output_scale=float(model.output_scale), span=float(geom.potential_span),
                   **res)
    print(json.dumps(summary, indent=1))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    T.save(str(out.with_suffix(".pt")), cfg, model, sol, hist)
    np.savez(out, theta=th, err_basis=err_b, err_full=err_f,
             wire_plane=np.array([c.electrode for c in geom.conductors]),
             wire_x=np.array([c.x for c in geom.conductors]),
             wire_y=np.array([c.y for c in geom.conductors]),
             **{f"hist_{k}": v for k, v in hist.as_arrays().items()},
             summary=json.dumps(summary), log="\n".join(log))
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
