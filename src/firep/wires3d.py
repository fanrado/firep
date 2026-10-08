"""Crossed periodic wire planes in 3D with Bloch-modulated line-charge rows.

:mod:`firep.crossed` represents each plane by one row of line charges, uniform
along every wire.  That is exact for one plane alone and nearly so for a drift
solve, but a crossed stack induces charge that varies *along* each wire.
Near the wire such a charge looks like ``lambda(t) ln r``, which no smooth
correction (a SIREN) can supply.  In a weighting solve, where one wire is at
unit potential and its crossed neighbours are grounded, that variation is
not small at all.

This module puts it into the analytic basis.  A row of plane P whose wire at
``xi = m p`` carries charge ``exp(i (q m p + beta t))`` per unit length (a
Bloch phase ``q`` from wire to wire, a plane wave ``beta`` along the wire) has,
between grounded plates at ``y_lo`` and ``y_hi``, the exactly harmonic
potential

.. math::

    F_{q\\beta}(\\xi, y, t) = k\\, e^{i\\beta t} \\sum_n e^{i(k_n + q)\\xi}\\,
        g(\\kappa_n; y, y_P), \\qquad
    \\kappa_n = \\sqrt{(k_n + q)^2 + \\beta^2},\\; k_n = n k,\\; k = 2\\pi/p,

with ``g`` the one-dimensional Green's function between the plates,
``g = sinh(kappa(y_< - y_lo)) sinh(kappa(y_hi - y_>)) / (kappa sinh(kappa H))``.
For ``q = beta = 0`` this is firep's de-trended row ``psi`` (the
:class:`firep.siren.HarmonicBaseline` monopole column), which holds the
logarithm in closed form.  So

.. math::

    F_{q\\beta} = e^{i(q\\xi + \\beta t)} \\Big[\\psi + k \\sum_{|n| \\le N}
        e^{i k_n \\xi} \\big(g(\\kappa_n) - g(|k_n|)\\big)\\Big],

and the bracketed sum is smooth and converges like ``1/n^2``.  The two dipoles
(source displaced across the wire and along the drift) are the exact
derivatives of ``F`` with respect to the source position.

Which ``(q, beta)`` a plane needs follows from scattering.  A source (a uniform
field, or one wire's Bloch components) has in-plane wavevectors ``G``.  Each
plane P adds multiples of its reciprocal vector ``g_P = (2 pi / p) n_P``.  We
close that set to a given order and cut it at ``|G| <= kcut``.  Each plane uses
the distinct reductions of the set to its own frame.  The coefficients are
fitted by least squares to the conductor potentials, as for every firep
analytic basis.  Coordinates are ``(x, y, z)``, ``y`` the drift axis, with a
plane at wire angle ``a`` (from ``+z``) having ``xi = x cos a - z sin a``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from .crossed import PlaneSpec, Landing, drift  # noqa: F401  (re-exported)
from .siren import HarmonicBaseline

TWO_PI = 2.0 * math.pi


def unit_vectors(a: float) -> tuple[np.ndarray, np.ndarray]:
    """Pitch direction ``n`` and wire direction ``d`` in the (x, z) plane."""
    return np.array([math.cos(a), -math.sin(a)]), np.array([math.sin(a), math.cos(a)])


# --------------------------------------------------------------------------
# wavevectors and modes
# --------------------------------------------------------------------------


def reciprocal_vectors(planes: list[PlaneSpec]) -> np.ndarray:
    """Distinct ``g_P = (2 pi / p) n_P`` (one per plane direction and pitch)."""
    out = []
    for p in planes:
        n, _ = unit_vectors(p.a)
        g = TWO_PI / p.pitch * n
        if not any(np.allclose(g, h) or np.allclose(g, -h) for h in out):
            out.append(g)
    return np.array(out)


def closure(sources: np.ndarray, gs: np.ndarray, kcut: float, order: int,
            with_order: bool = False):
    """``sources + sum_i m_i g_i`` with ``sum |m_i| <= order`` and ``|G| <= kcut``.

    With ``with_order`` also return the scattering order at which each
    wavevector was first reached (0 for the sources)."""
    def key(v):
        return (round(float(v[0]) * 1e7), round(float(v[1]) * 1e7))

    have = {key(s): (np.asarray(s, float), 0) for s in sources}
    front = [v for v, _ in have.values()]
    for o in range(1, order + 1):
        new = []
        for v in front:
            for g in gs:
                for s in (1.0, -1.0):
                    w = v + s * g
                    if np.hypot(*w) <= kcut + 1e-9 and key(w) not in have:
                        have[key(w)] = (w, o)
                        new.append(w)
        front = new
    G = np.array([v for v, _ in have.values()])
    if with_order:
        return G, np.array([o for _, o in have.values()])
    return G


def plane_modes(plane: PlaneSpec, G: np.ndarray, kres: float = 0.0,
                orders: np.ndarray | None = None) -> np.ndarray:
    """Distinct non-zero ``(q, beta)`` of plane P for wavevectors ``G``, one
    per complex-conjugate pair, ``q`` reduced to ``(-k/2, k/2]``.

    A mode within ``kres`` of one already kept (the uniform row ``(0, 0)``
    included) is dropped.  Such near-duplicates are beats between a supercell
    and the crossing pattern (e.g. 16 images with ``16 * 2 cos(35.7 deg) =
    25.986``).  They differ from their neighbour only by a modulation slower
    than the fitted region can resolve, so least squares can trade one for
    the other freely, and the two fill the drift region differently: left
    in, they plant a spurious potential far from the wires.  ``kres`` should
    be about ``2 pi`` over the extent of the fitted region.  Within a cluster
    the member reached at the lowest scattering order (``orders``) is kept,
    then the one with the smallest ``|beta|``, ``|q|``: the source modes
    themselves, not their beats."""
    n, d = unit_vectors(plane.a)
    k = TWO_PI / plane.pitch
    kx, beta = G @ n, G @ d
    q = kx - k * np.round(kx / k)
    if orders is None:
        orders = np.zeros(len(G), int)
    cand = {}
    for qi, bi, oi in zip(q, beta, orders):
        # canonical member of {(q, b), (-q, -b)}, q folded into (-k/2, k/2]
        if bi < -1e-9 or (abs(bi) <= 1e-9 and qi < -1e-9):
            qi, bi = -qi, -bi
        if qi <= -0.5 * k + 1e-9:
            qi += k
        key = (round(qi * 1e7), round(bi * 1e7))
        if key not in cand or oi < cand[key][2]:
            cand[key] = (qi, bi, int(oi))
    order = sorted(cand.values(), key=lambda m: (m[2], abs(m[1]), abs(m[0])))
    kept = [(0.0, 0.0)]
    for qi, bi, _ in order:
        def dist(a, b):
            dq = abs(a[0] - b[0])
            dq = min(dq, k - dq)                     # q is periodic in k
            return math.hypot(dq, a[1] - b[1])
        near = any(min(dist((qi, bi), m), dist((qi, bi), (-m[0], -m[1]))) < kres
                   for m in kept)
        if not near:
            kept.append((qi, bi))
    return np.array(kept[1:]).reshape(-1, 2)


# --------------------------------------------------------------------------
# the plate Green's function, stably
# --------------------------------------------------------------------------


def _green(kappa: torch.Tensor, y: torch.Tensor, yp: float, ylo: float, yhi: float):
    """``g(kappa; y, y_P)`` and ``dg/dy_P`` between grounded plates.

    ``kappa`` broadcasts against ``y``.  Written with ``exp(-kappa |dy|)`` and
    ``expm1`` so it neither overflows at large ``kappa`` nor loses precision
    as ``kappa -> 0``.
    """
    H = yhi - ylo
    above = y > yp
    A = torch.where(above, torch.full_like(y, yp - ylo), y - ylo)    # y_< - y_lo
    B = torch.where(above, yhi - y, torch.full_like(y, yhi - yp))    # y_hi - y_>
    ady = (y - yp).abs()
    small = kappa < 1e-12
    ks = torch.where(small, torch.ones_like(kappa), kappa)
    e1 = torch.exp(-ks * ady)
    oA = -torch.expm1(-2.0 * ks * A)        # 1 - e^{-2 k A}
    oB = -torch.expm1(-2.0 * ks * B)
    oH = -torch.expm1(-2.0 * ks * H)
    pA = 2.0 - oA                           # 1 + e^{-2 k A}
    pB = 2.0 - oB
    g = e1 * oA * oB / (2.0 * ks * oH)
    dg = torch.where(above, e1 * pA * oB, -e1 * oA * pB) / (2.0 * oH)
    g0 = A * B / H
    dg0 = torch.where(above, B / H, -A / H)
    g = torch.where(small, g0, g)
    dg = torch.where(small, dg0, dg)
    return g, dg


# --------------------------------------------------------------------------
# the solver
# --------------------------------------------------------------------------


@dataclass
class Problem:
    """``kind = "drift"``, or ``"weighting"`` with ``sense`` the sensing plane's
    name and ``images`` the supercell: wires ``m + j*images`` share a potential."""

    kind: str = "drift"
    sense: str | None = None
    images: int = 16


class Wires3D:
    """Analytic 3D potential of crossed periodic wire planes between plates.

    Build with :meth:`for_problem`, fit with :meth:`fit`, evaluate with
    :meth:`potential` (all right-hand sides) or, for a drift solve,
    :meth:`efield`.  Compatible with :func:`firep.crossed.drift`.
    """

    def __init__(self, planes: list[PlaneSpec], ylo: float, yhi: float,
                 v_ground: float, v_cathode: float, modes: list[np.ndarray],
                 problem: Problem, nterms: int = 24, device=None,
                 dtype=torch.float64, nterms_near: int = 256, near_dy: float = 0.6):
        self.planes = list(planes)
        self.ylo, self.yhi = float(ylo), float(yhi)
        self.v_ground, self.v_cathode = float(v_ground), float(v_cathode)
        self.problem = problem
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = dtype
        self.nterms = int(nterms)
        self.nterms_near = int(nterms_near)
        self.near_dy = float(near_dy)
        torch.set_default_dtype(dtype)
        self.rows = []
        for p in self.planes:
            stub = SimpleNamespace(ylo=self.ylo, yhi=self.yhi, width=p.pitch,
                                   v_ground=v_ground, v_cathode=v_cathode,
                                   cx=np.array([p.offset]), cy=np.array([p.y]),
                                   cr=np.array([p.radius]))
            self.rows.append(HarmonicBaseline(stub, "linear", 1, 64).to(self.device, dtype))
        self.modes = [torch.as_tensor(m, device=self.device, dtype=dtype) for m in modes]
        self.ncols_plane = [3 + 6 * len(m) for m in modes]
        self.ncols = sum(self.ncols_plane)
        self.coeff: torch.Tensor | None = None       # (ncols, nrhs)
        self.scale: torch.Tensor | None = None       # column normalisation

    # -- construction -------------------------------------------------------

    @classmethod
    def for_problem(cls, planes, faces, problem: Problem, kcut_pitches: float = 2.2,
                    order: int = 3, nterms: int = 24, device=None,
                    resolution: float = 150.0):
        """Choose the modes for a drift or weighting problem and build."""
        ylo, yhi, vg, vc = faces
        gs = reciprocal_vectors(planes)
        if problem.kind == "drift":
            sources = np.zeros((1, 2))
            pmin = min(p.pitch for p in planes)
        else:
            s = next(p for p in planes if p.name == problem.sense)
            n, _ = unit_vectors(s.a)
            N = int(problem.images)
            sources = np.array([(TWO_PI * a / (N * s.pitch)) * n for a in range(-(N // 2), N - N // 2)])
            pmin = s.pitch
        kcut = kcut_pitches * TWO_PI / pmin
        G, orders = closure(sources, gs, kcut, order, with_order=True)
        # Modulations slower than the fitted region resolves are beats
        # (see plane_modes); ``resolution`` is that region's extent in mm.
        modes = [plane_modes(p, G, TWO_PI / resolution, orders) for p in planes]
        return cls(planes, ylo, yhi, vg, vc, modes, problem, nterms, device)

    def describe(self) -> str:
        parts = [f"{p.name}: {len(m)} modes" for p, m in zip(self.planes, self.modes)]
        return f"{self.ncols} columns ({', '.join(parts)}), nterms {self.nterms}"

    # -- basis --------------------------------------------------------------

    def linear_part(self, xyz: torch.Tensor) -> torch.Tensor:
        if self.problem.kind != "drift":
            return torch.zeros_like(xyz[:, :1])
        t = (xyz[:, 1:2] - self.ylo) / (self.yhi - self.ylo)
        return self.v_ground + (self.v_cathode - self.v_ground) * t

    def _plane_cols(self, i: int, xyz: torch.Tensor) -> torch.Tensor:
        p = self.planes[i]
        ca, sa = math.cos(p.a), math.sin(p.a)
        xi_abs = xyz[:, 0:1] * ca - xyz[:, 2:3] * sa
        t = xyz[:, 0:1] * sa + xyz[:, 2:3] * ca
        y = xyz[:, 1:2]
        hb = self.rows[i].basis(torch.cat((xi_abs, y), dim=1))      # psi, X, Y
        psi, X, Y = hb[:, 0:1], hb[:, 1:2], hb[:, 2:3]
        cols = [psi, X, Y]
        modes = self.modes[i]
        if len(modes):
            r = p.radius
            xi = xi_abs - p.offset
            q, beta = modes[:, 0], modes[:, 1]                          # (M,)
            # High harmonics only matter within ~p/(2 pi n) of the plane: few
            # terms far from it, many near it (and on the wires).
            R = list(self._remainder(p, xi, y, q, beta, self.nterms))
            near = torch.nonzero((y[:, 0] - p.y).abs() < self.near_dy).flatten()
            if len(near):
                Rn = self._remainder(p, xi[near], y[near], q, beta, self.nterms_near)
                for a, b in zip(R, Rn):
                    a[near] = b
            Rr, Ri, dRr, dRi, yRr, yRi = R
            ph = q[None, :] * xi + beta[None, :] * t                               # (B,M)
            cp, sp = torch.cos(ph), torch.sin(ph)
            a_re, a_im = psi + Rr, Ri                                              # psi + R
            x_re = X + q * r * Ri - r * dRr                                        # X - i q r (psi+R) - r dR
            x_im = -q * r * (psi + Rr) - r * dRi
            y_re, y_im = Y + r * yRr, r * yRi
            for re, im in ((a_re, a_im), (x_re, x_im), (y_re, y_im)):
                cols.append(cp * re - sp * im)
                cols.append(sp * re + cp * im)
        return torch.cat(cols, dim=1)

    def _remainder(self, p, xi, y, q, beta, nterms):
        """``k sum_n e^{i k_n xi} (g(kappa_n) - g(|k_n|))`` (real, imaginary),
        its xi derivative, and its derivative in the source height."""
        k = TWO_PI / p.pitch
        n = torch.arange(-nterms, nterms + 1, device=xi.device, dtype=xi.dtype)
        kn = n * k                                                              # (L,)
        kap = torch.sqrt((kn[None, :] + q[:, None]) ** 2 + beta[:, None] ** 2)  # (M,L)
        g, dg = _green(kap[None], y[:, :, None], p.y, self.ylo, self.yhi)       # (B,M,L)
        g0, dg0 = _green(kn.abs()[None, :], y, p.y, self.ylo, self.yhi)          # (B,L)
        D = g - g0[:, None, :]
        Dy = dg - dg0[:, None, :]
        c, s = torch.cos(kn[None, :] * xi), torch.sin(kn[None, :] * xi)          # (B,L)
        return (k * torch.einsum("bl,bml->bm", c, D),
                k * torch.einsum("bl,bml->bm", s, D),
                -k * torch.einsum("bl,bml->bm", s * kn, D),
                k * torch.einsum("bl,bml->bm", c * kn, D),
                k * torch.einsum("bl,bml->bm", c, Dy),
                k * torch.einsum("bl,bml->bm", s, Dy))

    def basis(self, xyz: torch.Tensor) -> torch.Tensor:
        return torch.cat([self._plane_cols(i, xyz) for i in range(len(self.planes))], dim=1)

    # -- conductors ---------------------------------------------------------

    def surface_points(self, n_per: int, region: dict, rng: np.random.Generator):
        """Points on every plane's wire surfaces under a rectangle of the (x, z)
        plane, ``region = dict(angle=deg, u=(lo, hi), v=(lo, hi))`` in the frame
        of a plane at that angle (``u`` across its wires, ``v`` along).

        Returns points (n, 3), plane index, and wire index across its plane.
        """
        n0, d0 = unit_vectors(math.radians(region.get("angle", 0.0)))
        pts, which, wire = [], [], []
        for i, p in enumerate(self.planes):
            uu = rng.uniform(*region["u"], n_per)
            vv = rng.uniform(*region["v"], n_per)
            xz = uu[:, None] * n0[None] + vv[:, None] * d0[None]
            n, d = unit_vectors(p.a)
            xi = xz @ n - p.offset
            j = np.round(xi / p.pitch)
            t = xz @ d
            th = rng.uniform(0.0, TWO_PI, n_per)
            xi_s = j * p.pitch + p.radius * np.cos(th) + p.offset
            y = p.y + p.radius * np.sin(th)
            xz_s = xi_s[:, None] * n[None] + t[:, None] * d[None]
            pts.append(np.column_stack((xz_s[:, 0], y, xz_s[:, 1])))
            which.append(np.full(n_per, i))
            wire.append(j.astype(int))
        return np.vstack(pts), np.concatenate(which), np.concatenate(wire)

    def targets(self, pts, which, wire) -> np.ndarray:
        """Right-hand sides: conductor potential minus the linear part."""
        if self.problem.kind == "drift":
            v = np.array([self.planes[i].potential for i in which])
            t = (pts[:, 1] - self.ylo) / (self.yhi - self.ylo)
            lin = self.v_ground + (self.v_cathode - self.v_ground) * t
            return (v - lin)[:, None]
        si = next(i for i, p in enumerate(self.planes) if p.name == self.problem.sense)
        N = self.problem.images
        out = np.zeros((len(pts), N))
        on = which == si
        out[np.flatnonzero(on), np.mod(wire[on], N)] = 1.0
        return out

    def _eval_basis(self, pts: np.ndarray, block: int) -> torch.Tensor:
        out = []
        for s in range(0, len(pts), block):
            xyz = torch.as_tensor(pts[s:s + block], device=self.device, dtype=self.dtype)
            with torch.no_grad():
                out.append(self.basis(xyz).cpu())
        return torch.cat(out)

    def fit(self, n_per: int, region: dict, seed: int = 0, block: int = 1024) -> dict:
        """Least-squares coefficients on wire surfaces; returns the error."""
        rng = np.random.default_rng(seed)
        pts, which, wire = self.surface_points(n_per, region, rng)
        A = self._eval_basis(pts, block).double()
        scale = A.norm(dim=0).clamp_min(1e-300)
        A = A / scale
        b = torch.as_tensor(self.targets(pts, which, wire), dtype=torch.float64)
        sol = torch.linalg.lstsq(A, b, driver="gelsd").solution
        self.scale = scale.to(self.device, self.dtype)
        self.coeff = sol.to(self.device, self.dtype)
        return self.surface_error(n_per // 2, region, seed + 1, block)

    def surface_error(self, n_per: int, region: dict, seed: int = 1, block: int = 1024) -> dict:
        rng = np.random.default_rng(seed)
        pts, which, wire = self.surface_points(n_per, region, rng)
        v = self.potential(pts, block)
        err = v - self.targets(pts, which, wire) - (
            self._lin_np(pts) if self.problem.kind == "drift" else 0.0)
        out = {}
        for i, p in enumerate(self.planes):
            e = err[which == i]
            out[p.name] = dict(rms=float(np.sqrt(np.mean(e ** 2))), max=float(np.abs(e).max()))
        return out

    def _lin_np(self, pts):
        t = (pts[:, 1] - self.ylo) / (self.yhi - self.ylo)
        return (self.v_ground + (self.v_cathode - self.v_ground) * t)[:, None]

    # -- evaluation ---------------------------------------------------------

    def _phi(self, xyz: torch.Tensor) -> torch.Tensor:
        return self.linear_part(xyz) + (self.basis(xyz) / self.scale) @ self.coeff

    def potential(self, pts: np.ndarray, block: int = 2048) -> np.ndarray:
        """All right-hand sides at ``pts``, shape (n, nrhs)."""
        out = []
        for s in range(0, len(pts), block):
            xyz = torch.as_tensor(pts[s:s + block], device=self.device, dtype=self.dtype)
            with torch.no_grad():
                out.append(self._phi(xyz).cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, self.coeff.shape[1]))

    def efield(self, xyz: np.ndarray, block: int = 8192) -> np.ndarray:
        """``-grad Phi`` of the first right-hand side, V/mm."""
        out = []
        for s in range(0, len(xyz), block):
            p = torch.as_tensor(xyz[s:s + block], device=self.device,
                                dtype=self.dtype).requires_grad_(True)
            (g,) = torch.autograd.grad(self._phi(p)[:, 0].sum(), p)
            out.append(-g.detach().cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, 3))

    def gap_distance(self, xyz: np.ndarray):
        d = np.empty((len(xyz), len(self.planes)))
        for i, p in enumerate(self.planes):
            n, _ = unit_vectors(p.a)
            xi = xyz[:, 0] * n[0] + xyz[:, 2] * n[1] - p.offset
            xi = xi - p.pitch * np.round(xi / p.pitch)
            d[:, i] = np.hypot(xi, xyz[:, 1] - p.y) - p.radius
        j = np.argmin(d, axis=1)
        return d[np.arange(len(xyz)), j], j

    def wire_index(self, plane: str, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nearest wire of ``plane`` and the impact relative to it, in pitches."""
        p = next(q for q in self.planes if q.name == plane)
        n, _ = unit_vectors(p.a)
        xi = (xyz[:, 0] * n[0] + xyz[:, 2] * n[1] - p.offset) / p.pitch
        j = np.round(xi)
        return j.astype(int), xi - j
