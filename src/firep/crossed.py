"""Crossed wire planes in three dimensions, from one periodic row per plane.

A drift solve in :mod:`firep.siren` writes the potential as a linear ramp plus,
for each conductor, the exact potential of an infinite periodic row of line
charges (and its two dipoles), each de-trended to vanish on the two faces.
Every such row depends only on the transverse coordinate *across its own
wires* and on the drift coordinate.  Rotate the transverse coordinate and the
row is still exactly harmonic, now in three dimensions, and still periodic,
now along its own plane's pitch direction.

So a stack of wire planes at different stereo angles has the analytic basis

.. math::

    \\Phi(x, y, z) = \\Phi_{\\mathrm{lin}}(y)
        + \\sum_P \\big[ c_P\\,\\psi_P(\\xi_P, y) + d_P\\,\\partial_\\xi\\psi_P
                       + e_P\\,\\partial_y\\psi_P \\big],
    \\qquad \\xi_P = x\\cos a_P - z\\sin a_P ,

with ``a_P`` the wire angle from ``+z`` (the firep ``lattice.angle``
convention: angle 0 means wires along ``z`` and pitch along ``x``).  The
coefficients are fitted by least squares to the conductor potentials, exactly
as firep's warm start does in 2D.

What this basis cannot represent is a line charge that varies *along* a wire.
In a crossed stack each plane sees its neighbours' non-uniform fields, which
vary along its wires; but those fields decay as ``exp(-2 pi dy / p)`` away from
the plane that makes them, about 0.2% over one 4.71 mm gap.  The least-squares
residual on the wire surfaces measures what is left, and a SIREN correction
(:class:`CrossedSiren`) can remove it.

Setting every angle to zero and giving the planes transverse offsets recovers
the 2D model with shifted U and V lattices: the "phase slice" model, solved by
the same code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from . import bias as bias_mod
from .config import Config
from .response import drift_speed
from .siren import HarmonicBaseline, Siren


@dataclass(frozen=True)
class PlaneSpec:
    """One wire plane: a periodic lattice of wires at a stereo angle."""

    name: str
    y: float          # plane position along the drift axis [mm]
    pitch: float      # [mm], measured across the wires
    radius: float     # [mm]
    potential: float  # [V]
    angle: float = 0.0   # wire direction, degrees from +z about the drift axis
    offset: float = 0.0  # [mm], position of a wire along this plane's pitch axis

    @property
    def a(self) -> float:
        return math.radians(self.angle)


def planes_from_config(cfg: Config, angles: dict[str, float] | None = None,
                       offsets: dict[str, float] | None = None,
                       potentials: dict[str, float] | None = None) -> list[PlaneSpec]:
    """Plane specs from a firep 2D drift config.

    Angles and offsets default to the config's ``lattice.angle``/``offset`` and
    may be overridden per electrode name; so may potentials.
    """
    sol = bias_mod.solve(cfg)
    angles, offsets, potentials = angles or {}, offsets or {}, potentials or {}
    out = []
    for e in cfg.electrodes_by_y:
        if e.kind != "wire" or e.lattice.count != 1:
            raise ValueError("crossed planes need one wire per electrode per period")
        out.append(PlaneSpec(
            name=e.name, y=float(e.plane), pitch=float(e.lattice.pitch),
            radius=float(e.shape.radius),
            potential=float(potentials.get(e.name, sol.electrodes[e.name])),
            angle=float(angles.get(e.name, e.lattice.angle)),
            offset=float(offsets.get(e.name, e.lattice.offset))))
    return out


def faces_from_config(cfg: Config) -> tuple[float, float, float, float]:
    """``(ylo, yhi, v_ground, v_cathode)`` of a drift config."""
    sol = bias_mod.solve(cfg)
    ylo, yhi = cfg.domain.bounds.y
    return float(ylo), float(yhi), float(sol.ground), float(sol.cathode)


class CrossedField(nn.Module):
    """Exactly harmonic potential of crossed periodic wire planes.

    Coordinates are ``(x, y, z)`` in mm, ``y`` the drift axis.  The model has
    ``3 * len(planes)`` coefficients (``multipole=1``).
    """

    def __init__(self, planes: list[PlaneSpec], ylo: float, yhi: float,
                 v_ground: float, v_cathode: float, multipole: int = 1,
                 wall_harmonics: int = 64):
        super().__init__()
        self.planes = list(planes)
        self.ylo, self.yhi = float(ylo), float(yhi)
        self.v_ground, self.v_cathode = float(v_ground), float(v_cathode)
        rows = []
        for p in self.planes:
            stub = SimpleNamespace(
                ylo=self.ylo, yhi=self.yhi, width=p.pitch, v_ground=v_ground,
                v_cathode=v_cathode, cx=np.array([p.offset]), cy=np.array([p.y]),
                cr=np.array([p.radius]))
            rows.append(HarmonicBaseline(stub, "linear", multipole, wall_harmonics))
        self.rows = nn.ModuleList(rows)
        dt = torch.get_default_dtype()
        self.register_buffer("cos_a", torch.tensor([math.cos(p.a) for p in planes], dtype=dt))
        self.register_buffer("sin_a", torch.tensor([math.sin(p.a) for p in planes], dtype=dt))
        self.ncols_per = 1 + 2 * multipole
        self.coeff = nn.Parameter(torch.zeros(len(planes) * self.ncols_per, dtype=dt))
        self.correction: nn.Module | None = None

    # -- coordinates --------------------------------------------------------

    def xi(self, xyz: torch.Tensor, i: int) -> torch.Tensor:
        """Coordinate across plane ``i``'s wires, shape ``(n, 1)``."""
        return xyz[:, 0:1] * self.cos_a[i] - xyz[:, 2:3] * self.sin_a[i]

    def plane_xy(self, xyz: torch.Tensor, i: int) -> torch.Tensor:
        return torch.cat((self.xi(xyz, i), xyz[:, 1:2]), dim=1)

    # -- potential ----------------------------------------------------------

    def linear_part(self, xyz: torch.Tensor) -> torch.Tensor:
        t = (xyz[:, 1:2] - self.ylo) / (self.yhi - self.ylo)
        return self.v_ground + (self.v_cathode - self.v_ground) * t

    def basis(self, xyz: torch.Tensor) -> torch.Tensor:
        return torch.cat([row.basis(self.plane_xy(xyz, i))
                          for i, row in enumerate(self.rows)], dim=1)

    def baseline(self, xyz: torch.Tensor) -> torch.Tensor:
        return self.linear_part(xyz) + self.basis(xyz) @ self.coeff[:, None]

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        v = self.baseline(xyz)
        if self.correction is not None:
            v = v + self.correction(xyz)
        return v

    # -- conductors ---------------------------------------------------------

    def surface_points(self, n_per: int, span: float, rng: np.random.Generator):
        """Points on every plane's wire surfaces within ``|t| < span/2`` along
        the wires, and the potential each should have."""
        pts, vals = [], []
        for p in self.planes:
            th = rng.uniform(0.0, 2.0 * np.pi, n_per)
            t = rng.uniform(-0.5 * span, 0.5 * span, n_per)
            k = rng.integers(-3, 4, n_per)          # a few neighbouring wires
            xi = p.offset + k * p.pitch + p.radius * np.cos(th)
            y = p.y + p.radius * np.sin(th)
            c, s = math.cos(p.a), math.sin(p.a)
            # (xi, t) -> (x, z): xi = x c - z s, t = x s + z c
            x = xi * c + t * s
            z = -xi * s + t * c
            pts.append(np.column_stack((x, y, z)))
            vals.append(np.full(n_per, p.potential))
        return np.vstack(pts), np.concatenate(vals)

    @torch.no_grad()
    def fit(self, n_per: int = 4096, span: float = 60.0, seed: int = 0) -> dict:
        """Least-squares coefficients from wire-surface potentials.

        Returns the RMS and max surface error per plane, in volts.
        """
        rng = np.random.default_rng(seed)
        pts, vals = self.surface_points(n_per, span, rng)
        dev, dt = self.coeff.device, self.coeff.dtype
        xyz = torch.as_tensor(pts, device=dev, dtype=dt)
        a = self.basis(xyz).double().cpu()
        b = (torch.as_tensor(vals, device=dev, dtype=dt)[:, None]
             - self.linear_part(xyz)).double().cpu()
        sol = torch.linalg.lstsq(a, b, driver="gelsd").solution
        self.coeff.copy_(sol[:, 0].to(device=dev, dtype=dt))
        return self.surface_error(n_per, span, seed + 1)

    @torch.no_grad()
    def surface_error(self, n_per: int = 4096, span: float = 60.0, seed: int = 1) -> dict:
        rng = np.random.default_rng(seed)
        pts, vals = self.surface_points(n_per, span, rng)
        dev, dt = self.coeff.device, self.coeff.dtype
        v = self(torch.as_tensor(pts, device=dev, dtype=dt))[:, 0].cpu().numpy()
        err = v - vals
        out = {}
        for i, p in enumerate(self.planes):
            e = err[i * n_per:(i + 1) * n_per]
            out[p.name] = dict(rms=float(np.sqrt(np.mean(e * e))),
                               max=float(np.max(np.abs(e))))
        return out

    def gap_distance(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Distance to the nearest wire surface and the index of its plane."""
        d = np.empty((len(xyz), len(self.planes)))
        for i, p in enumerate(self.planes):
            xi = xyz[:, 0] * math.cos(p.a) - xyz[:, 2] * math.sin(p.a) - p.offset
            xi = xi - p.pitch * np.round(xi / p.pitch)
            d[:, i] = np.hypot(xi, xyz[:, 1] - p.y) - p.radius
        j = np.argmin(d, axis=1)
        return d[np.arange(len(xyz)), j], j

    def efield(self, xyz: np.ndarray, block: int = 65536) -> np.ndarray:
        """``-grad Phi`` in V/mm at ``xyz`` (numpy in, numpy out)."""
        dev, dt = self.coeff.device, self.coeff.dtype
        out = []
        for s in range(0, len(xyz), block):
            p = torch.as_tensor(xyz[s:s + block], device=dev, dtype=dt).requires_grad_(True)
            (g,) = torch.autograd.grad(self(p).sum(), p)
            out.append(-g.detach().cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, 3))


# --------------------------------------------------------------------------
# drift
# --------------------------------------------------------------------------


@dataclass
class Landing:
    """Where each traced electron ended, and how long it took."""

    label: np.ndarray       # plane name, "mesh", "cathode" or "stalled"
    time: np.ndarray        # transit time from the start [us]
    end: np.ndarray         # final position (n, 3)
    paths: list | None = None  # per electron: (k, 4) array of (x, y, z, t)


def drift(model: CrossedField, start: np.ndarray, max_steps: int = 40000,
          step_max: float = 0.5, step_frac: float = 0.5, temperature: float = 87.3,
          store_every: int = 0) -> Landing:
    """Trace electrons along ``-E`` from ``start`` (n, 3) until they land.

    As :func:`firep.physics.drift_paths`: RK2 on the unit drift direction with a
    step that is a fraction of the distance to the nearest wire.  Time
    accumulates at the Walkowiak speed of the local field.  ``store_every > 0``
    keeps every ``k``-th point of each path (and the last).
    """
    pos = np.array(start, dtype=float)
    n = len(pos)
    alive = np.ones(n, dtype=bool)
    label = np.full(n, "stalled", dtype=object)
    t = np.zeros(n)
    paths = [[np.r_[p, 0.0]] for p in pos] if store_every else None
    names = [p.name for p in model.planes]

    def direction(p):
        e = model.efield(p)
        mag = np.linalg.norm(e, axis=1)
        return -e / np.maximum(mag, 1e-30)[:, None], mag

    for step in range(max_steps):
        idx = np.flatnonzero(alive)
        if not len(idx):
            break
        p = pos[idx]
        gap, _ = model.gap_distance(p)
        h = np.clip(step_frac * gap, 1e-4, step_max)[:, None]
        d0, _ = direction(p)
        mid = p + 0.5 * h * d0
        dm, emag = direction(mid)
        new = p + h * dm
        v = drift_speed(emag, "walkowiak", temperature, 0.0)
        t[idx] += h[:, 0] / np.maximum(v, 1e-6)
        pos[idx] = new
        if store_every and step % store_every == 0:
            for j, k in enumerate(idx):
                paths[k].append(np.r_[new[j], t[k]])
        gap, which = model.gap_distance(new)
        hit = gap <= 1e-3
        for j in np.flatnonzero(hit):
            label[idx[j]] = names[which[j]]
        alive[idx[hit]] = False
        low = ~hit & (new[:, 1] <= model.ylo)
        label[idx[low]] = "mesh"
        alive[idx[low]] = False
        high = ~hit & (new[:, 1] >= model.yhi)
        label[idx[high]] = "cathode"
        alive[idx[high]] = False

    if store_every:
        for k in range(n):
            paths[k].append(np.r_[pos[k], t[k]])
        paths = [np.array(pk) for pk in paths]
    return Landing(label=np.array(label, dtype=str), time=t, end=pos, paths=paths)


# --------------------------------------------------------------------------
# lattice bookkeeping
# --------------------------------------------------------------------------


def slice_offsets(planes: list[PlaneSpec], ref: str, m: np.ndarray | int,
                  z: np.ndarray | float) -> dict[str, np.ndarray]:
    """Offsets of the phase-slice model at W-wire ``m`` and height ``z``.

    In the crossed geometry, a point at ``x = m p`` (on the reference plane's
    wire ``m``) and height ``z`` sits at ``xi_P - offset_P`` across plane P's
    wires.  The phase-slice model keeps every plane at angle zero and shifts
    plane P so that the same point has the same position relative to it:
    ``offset'_P = m p - (xi_P - offset_P)``, folded into one pitch.
    """
    r = next(p for p in planes if p.name == ref)
    m = np.asarray(m, dtype=float)
    z = np.asarray(z, dtype=float)
    out = {}
    for p in planes:
        xi = m * r.pitch * math.cos(p.a) - z * math.sin(p.a) - p.offset
        off = m * r.pitch - xi
        out[p.name] = np.mod(off + 0.5 * p.pitch, p.pitch) - 0.5 * p.pitch
    return out


def aligned(planes: list[PlaneSpec], offsets: dict[str, float] | None = None) -> list[PlaneSpec]:
    """The same planes at angle zero, optionally with new offsets."""
    offsets = offsets or {}
    return [replace(p, angle=0.0, offset=float(offsets.get(p.name, p.offset)))
            for p in planes]


# --------------------------------------------------------------------------
# a SIREN correction for the along-wire coupling
# --------------------------------------------------------------------------


class LatticeEncoding(nn.Module):
    """Features for the coupling correction.

    ``sin``/``cos`` of ``2 pi k xi_P / p_P`` for ``k = 1..h`` and each distinct
    plane direction (periodic on every lattice), and for each plane a smooth
    decay ``1 / cosh(2 pi (y - y_P) / p_P)``: the coupling a plane's
    neighbours feel is a non-uniform field that falls off as
    ``exp(-2 pi |dy| / p)`` away from the plane making it.
    """

    def __init__(self, planes: list[PlaneSpec], harmonics: int, y_center: float,
                 y_scale: float):
        super().__init__()
        dirs = {}
        for p in planes:
            dirs.setdefault(round(p.angle, 9), p)
        dt = torch.get_default_dtype()
        kx, kz = [], []
        for p in dirs.values():
            for k in range(1, harmonics + 1):
                kx.append(2 * math.pi * k * math.cos(p.a) / p.pitch)
                kz.append(-2 * math.pi * k * math.sin(p.a) / p.pitch)
        self.register_buffer("kx", torch.tensor(kx, dtype=dt))
        self.register_buffer("kz", torch.tensor(kz, dtype=dt))
        self.register_buffer("yp", torch.tensor([p.y for p in planes], dtype=dt))
        self.register_buffer("ky", torch.tensor([2 * math.pi / p.pitch for p in planes],
                                                dtype=dt))
        self.y_center, self.y_scale = float(y_center), float(y_scale)
        self.out_features = 2 * len(kx) + len(planes) + 1

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        ph = xyz[:, 0:1] * self.kx[None, :] + xyz[:, 2:3] * self.kz[None, :]
        y = xyz[:, 1:2]
        decay = 1.0 / torch.cosh(self.ky[None, :] * (y - self.yp[None, :]))
        yh = (y - self.y_center) / self.y_scale
        return torch.cat((torch.sin(ph), torch.cos(ph), decay, yh), dim=1)


class CrossedSiren(nn.Module):
    """``s * N(enc(x, y, z)) * w(y)``: a SIREN correction that vanishes on both
    faces through the envelope ``w(y) = 4 t (1 - t)``, ``t`` the normalised
    height, so the face conditions stay exact."""

    def __init__(self, planes: list[PlaneSpec], ylo: float, yhi: float,
                 harmonics: int = 3, hidden: int = 128, layers: int = 3,
                 omega0: float = 1.0, scale: float = 1.0):
        super().__init__()
        self.ylo, self.yhi = float(ylo), float(yhi)
        # Resolve the wire region: scale y on the electrode stack, not the drift.
        ys = [p.y for p in planes]
        yc = 0.5 * (min(ys) + max(ys))
        self.enc = LatticeEncoding(planes, harmonics, yc, max(ys) - min(ys) + 10.0)
        self.net = Siren(self.enc.out_features, hidden, layers, omega0, omega0,
                         final_init_scale=0.01)
        self.scale = float(scale)

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        t = (xyz[:, 1:2] - self.ylo) / (self.yhi - self.ylo)
        return self.scale * self.net(self.enc(xyz)) * (4.0 * t * (1.0 - t))


def train_correction(model: CrossedField, steps: int = 3000, lr: float = 1e-4,
                     n_bulk: int = 4096, n_surface: int = 1024, span: float = 60.0,
                     w_pde: float = 1.0, seed: int = 0, log=None, log_every: int = 250):
    """Fit ``model.correction`` (created if absent) to remove the wire-surface
    residual of the baseline while keeping the correction harmonic.

    The baseline is exactly harmonic, so the PDE residual involves only the
    correction.  Bulk points are drawn near the wire planes, where the
    coupling lives; far from them the correction must and does decay.
    """
    from .siren import laplacian

    dev, dt = model.coeff.device, model.coeff.dtype
    if model.correction is None:
        model.correction = CrossedSiren(model.planes, model.ylo, model.yhi).to(dev, dt)
    corr = model.correction
    model.coeff.requires_grad_(False)
    opt = torch.optim.Adam(corr.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    ys = [p.y for p in model.planes]
    y0, y1 = max(model.ylo, min(ys) - 5.0), max(ys) + 10.0
    pitch = max(p.pitch for p in model.planes)
    hist = []
    for step in range(steps + 1):
        sp, sv = model.surface_points(n_surface, span, rng)
        bulk = np.column_stack((rng.uniform(-0.5 * span, 0.5 * span, n_bulk),
                                rng.uniform(y0, y1, n_bulk),
                                rng.uniform(-0.5 * span, 0.5 * span, n_bulk)))
        gap, _ = model.gap_distance(bulk)
        bulk = bulk[gap > 1e-3]
        sp_t = torch.as_tensor(sp, device=dev, dtype=dt)
        sv_t = torch.as_tensor(sv, device=dev, dtype=dt)
        surf = (model(sp_t)[:, 0] - sv_t).pow(2).mean()
        lap = laplacian(corr, torch.as_tensor(bulk, device=dev, dtype=dt))
        pde = (lap * pitch * pitch).pow(2).mean()
        loss = surf + w_pde * pde
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0:
            rec = dict(step=step, surf_rms=float(surf.sqrt()), pde_rms=float(pde.sqrt()))
            hist.append(rec)
            if log:
                log(rec)
    return hist
