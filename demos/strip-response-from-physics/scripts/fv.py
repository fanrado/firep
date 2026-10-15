#!/usr/bin/env python3
"""Finite-volume solver for the PDVD anode with its FR4 boards (the field of
the nominal 3D model), and the uniform-permittivity variants as references.

The cell is the rectangle of ``pdvd.cell_size`` in the problem's own frame
(rotated about y so the sensing strips run along z'), periodic in x' and z',
on a uniform transverse grid (spacing ``h`` across, the nearest to ``h`` that
divides the period along).  In y the grid is uniform with spacing ``h`` from
below the grounded face's reach of the anode up to ``y_fine``, then grows
geometrically to the cathode.  Every layer height is a grid plane.

Each cell (between eight nodes) has the permittivity of its centre: FR4 in a
board outside the holes, liquid argon elsewhere (``medium = "fr4"``), FR4 even
in the holes (``"fr4solid"``), or liquid argon throughout (``"lar"``).
Copper nodes and both faces are Dirichlet.  The symmetric finite-volume
operator is solved by Jacobi-preconditioned conjugate gradients, matrix-free
on the GPU.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdvd as P  # noqa: E402


def y_grid(h: float, y_fine: float = 20.0, growth: float = 1.06, dy_max: float = 4.0):
    """Nodes from the grounded face to the cathode: uniform ``h`` up to
    ``y_fine`` (all layer heights fall on it), then growing by ``growth``."""
    n = int(round((y_fine - P.Y_LO) / h))
    ys = list(P.Y_LO + h * np.arange(n + 1))
    dy = h
    while ys[-1] < P.Y_HI:
        dy = min(dy * growth, dy_max)
        ys.append(min(ys[-1] + dy, P.Y_HI))
    ys = np.array(ys)
    for p in P.PLANES:
        assert np.min(np.abs(ys - p.y)) < 1e-9, "a layer is not on the grid"
    return ys


@dataclass
class FVSolution:
    problem: str
    medium: str
    theta: float           # frame rotation (deg)
    Lx: float
    Lz: float
    hx: float
    hz: float
    y: np.ndarray
    V: torch.Tensor        # (ny, nx, nz)
    iterations: int
    rel_residual: float

    def physical(self, xl, zl):
        c, s = math.cos(math.radians(self.theta)), math.sin(math.radians(self.theta))
        return c * xl + s * zl, -s * xl + c * zl

    def local(self, x, z):
        c, s = math.cos(math.radians(self.theta)), math.sin(math.radians(self.theta))
        return c * x - s * z, s * x + c * z


class FVProblem:
    """The finite-volume operator of one problem, built once and solved for
    any boundary values and free charge.

    ``geom``: "fr4" (the real holes, 3D), "slots" or "slice" (2D models:
    one cell along z).  ``medium``: "fr4" (FR4 in the boards outside the
    openings), "fr4solid" or "lar" (liquid argon throughout; the boards are
    then only geometry, for the exposed-surface bookkeeping).  Free charge
    ``q`` at a node (units eps0 V mm) enters its flux balance as
    ``sum_Q F_PQ = -q``."""

    def __init__(self, problem: str, medium: str = "fr4", h: float = 0.05, n_strips: int | None = None,
                 device="cuda:0", dtype=torch.float64, y_fine: float = 20.0, geom: str = "fr4",
                 z0: float = 0.0):
        if problem != "drift" and n_strips is None:
            n_strips = P.N_WEIGHT[problem]
        self.problem, self.medium, self.geom, self.z0, self.n_strips = problem, medium, geom, z0, n_strips
        self.dev, self.dt = torch.device(device), dtype
        two_d = geom in ("slots", "slice")
        Lx, Lz = P.cell_size(geom if two_d else "fr4", problem, n_strips)
        th = 0.0 if two_d else P.frame_angle(problem)
        nx = int(round(Lx / h))
        nz = 1 if two_d else max(1, int(round(Lz / h)))
        hx, hz = Lx / nx, Lz / nz
        y = y_grid(h, y_fine)
        ny = len(y)
        self.Lx, self.Lz, self.hx, self.hz, self.theta, self.y = Lx, Lz, hx, hz, th, y
        self.shape = (ny, nx, nz)
        xl = np.arange(nx) * hx
        zl = np.full(1, z0) if two_d else np.arange(nz) * hz
        self.xl, self.zl = xl, zl
        c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
        self.to_phys = lambda a, b: (c * a + s * b, -s * a + c * b)  # noqa: E731
        opening = P.open_sdf(geom, z0)
        XC, ZC = np.meshgrid(xl + hx / 2, zl + (0 if two_d else hz / 2), indexing="ij")
        hole = opening(*self.to_phys(XC, ZC)) < 0             # as staircase_open
        yc = 0.5 * (y[1:] + y[:-1])
        board = np.zeros((ny - 1, nx, nz), bool)
        for b0, b1 in P.BOARDS:
            board[(yc > b0) & (yc < b1)] = ~hole[None]
        self.board = torch.as_tensor(board, device=self.dev)
        eps = np.full((ny - 1, nx, nz), P.EPS_LAR, dtype=np.float32)
        if medium in ("fr4", "fr4solid"):
            for b0, b1 in P.BOARDS:
                inb = (yc > b0) & (yc < b1)
                eps[inb] = (np.where(hole, P.EPS_LAR, P.EPS_FR4) if medium == "fr4"
                            else np.full(hole.shape, P.EPS_FR4))[None]
        T = lambda a: torch.as_tensor(a, device=self.dev, dtype=dtype)  # noqa: E731
        E = T(eps)
        dyf = T(np.diff(y))[:, None, None]
        Ep = torch.cat((E[:1], E, E[-1:]), 0)
        dyp = torch.cat((dyf[:1], dyf, dyf[-1:]), 0)
        lower, upper = Ep[:-1], Ep[1:]
        hl, hu = 0.5 * dyp[:-1], 0.5 * dyp[1:]
        hl[0], hu[-1] = 0.0, 0.0
        ex = (hl * (lower + torch.roll(lower, 1, 2)) + hu * (upper + torch.roll(upper, 1, 2))) / 2
        ez = (hl * (lower + torch.roll(lower, 1, 1)) + hu * (upper + torch.roll(upper, 1, 1))) / 2
        ey = 0.25 * (E + torch.roll(E, 1, 1) + torch.roll(E, 1, 2) + torch.roll(torch.roll(E, 1, 1), 1, 2))
        self.cx = ex * (hz / hx)
        self.cz = ez * (hx / hz) if nz > 1 else torch.zeros_like(ez)
        self.cy = ey * (hx * hz) / dyf
        del Ep, lower, upper
        self._E, self._dyf, self._dyp = E, dyf, dyp
        fixed = torch.zeros(self.shape, dtype=torch.bool, device=self.dev)
        fixed[0], fixed[-1] = True, True
        XN, ZN = np.meshgrid(xl, zl, indexing="ij")
        self.XP, self.ZP = self.to_phys(XN, ZN)
        self.cu = {}
        for p in P.PLANES:
            j = int(np.argmin(np.abs(y - p.y)))
            cu = torch.as_tensor(P.layer_sdf(p, geom if two_d else "fr4", z0)(self.XP, self.ZP) < 0, device=self.dev)
            self.cu[p.name] = (j, cu)
            fixed[j] |= cu
        self.fixed, self.free = fixed, ~fixed
        diag = self.cx + torch.roll(self.cx, 1, 1) + self.cz + torch.roll(self.cz, 1, 2)
        diag[:-1] += self.cy
        diag[1:] += self.cy
        self.Minv = torch.where(self.free, 1.0 / diag, torch.zeros_like(diag))
        self.set_values()

    def set_values(self, potentials: dict | None = None, v_hi: float | None = None):
        """Boundary values: the layers (default nominal biases, or the
        weighting problem's) and the faces."""
        val = torch.zeros(self.shape, device=self.dev, dtype=self.dt)
        ylo, yhi, vlo, vhi = P.faces(self.problem)
        val[0], val[-1] = vlo, (vhi if v_hi is None else v_hi)
        for p in P.PLANES:
            j, cu = self.cu[p.name]
            v = (np.full(self.XP.shape, potentials[p.name]) if potentials is not None
                 else P.voltage_fn(p, self.problem, self.n_strips, "fr4")(self.XP, self.ZP))
            val[j] = torch.where(cu, torch.as_tensor(v, device=self.dev, dtype=self.dt), val[j])
        self.val = val

    def L(self, v):
        out = torch.zeros_like(v)
        f = self.cx * (torch.roll(v, -1, 1) - v)
        out -= f - torch.roll(f, 1, 1)
        f = self.cz * (torch.roll(v, -1, 2) - v)
        out -= f - torch.roll(f, 1, 2)
        f = self.cy * (v[1:] - v[:-1])
        out[:-1] -= f
        out[1:] += f
        return out

    def solve(self, q=None, x0=None, homogeneous: bool = False, tol: float = 1e-8, maxit: int = 200000,
              log=None):
        """``(V, iterations, relative residual)``.  ``homogeneous``: zero on
        every fixed node (the field of the free charge alone).  ``x0``: a
        starting potential (warm start)."""
        zero = torch.zeros(self.shape, device=self.dev, dtype=self.dt)
        free = self.free
        b = zero if homogeneous else torch.where(free, -self.L(torch.where(self.fixed, self.val, zero)), zero)
        if q is not None:
            b = b + torch.where(free, q, zero)
        Ax = lambda v: torch.where(free, self.L(torch.where(free, v, zero)), zero)  # noqa: E731
        u = zero.clone() if x0 is None else torch.where(free, x0, zero)
        r = b - Ax(u)
        b2 = float((b * b).sum().sqrt()) or 1.0
        zz = self.Minv * r
        pv = zz.clone()
        rz = (r * zz).sum()
        rn = float((r * r).sum().sqrt())
        it = 0
        if rn >= tol * b2:
            for it in range(1, maxit + 1):
                qv = Ax(pv)
                alpha = rz / (pv * qv).sum()
                u += alpha * pv
                r -= alpha * qv
                if it % 50 == 0:
                    rn = float((r * r).sum().sqrt())
                    if log and it % 2000 == 0:
                        log(f"cg {it} |r|/|b| {rn / b2:.2e}")
                    if rn < tol * b2:
                        break
                zz = self.Minv * r
                rz_new = (r * zz).sum()
                pv = zz + (rz_new / rz) * pv
                rz = rz_new
        V = torch.where(free, u, zero if homogeneous else self.val)
        return V, it, rn / b2

    def _lar_coefficients(self):
        """Face coefficients from the liquid-argon (non-board) cells only:
        the flux through the liquid-argon part of each control-volume face."""
        if hasattr(self, "cxL"):
            return
        ny, nx, nz = self.shape
        E = self._E * (~self.board).to(self._E.dtype)
        dyf, dyp = self._dyf, self._dyp
        Ep = torch.cat((E[:1], E, E[-1:]), 0)
        lower, upper = Ep[:-1], Ep[1:]
        hl, hu = 0.5 * dyp[:-1], 0.5 * dyp[1:]
        hl[0], hu[-1] = 0.0, 0.0
        ex = (hl * (lower + torch.roll(lower, 1, 2)) + hu * (upper + torch.roll(upper, 1, 2))) / 2
        ez = (hl * (lower + torch.roll(lower, 1, 1)) + hu * (upper + torch.roll(upper, 1, 1))) / 2
        ey = 0.25 * (E + torch.roll(E, 1, 1) + torch.roll(E, 1, 2) + torch.roll(torch.roll(E, 1, 1), 1, 2))
        self.cxL = ex * (self.hz / self.hx)
        self.czL = ez * (self.hx / self.hz) if nz > 1 else torch.zeros_like(ez)
        self.cyL = ey * (self.hx * self.hz) / dyf

    def L_lar(self, v):
        out = torch.zeros_like(v)
        f = self.cxL * (torch.roll(v, -1, 1) - v)
        out -= f - torch.roll(f, 1, 1)
        f = self.czL * (torch.roll(v, -1, 2) - v)
        out -= f - torch.roll(f, 1, 2)
        f = self.cyL * (v[1:] - v[:-1])
        out[:-1] -= f
        out[1:] += f
        return out

    def solve_neumann(self, S, x0=None, tol: float = 1e-8, maxit: int = 100000, log=None, g=None):
        """The potential with zero normal field on the liquid-argon side of
        the nodes ``S`` (bool, node shape): at those nodes the flux balance
        of the liquid-argon part of the control volume replaces the full one
        (a charged insulator surface in equilibrium).  The system is not
        symmetric; Jacobi-preconditioned BiCGSTAB.  ``g`` (node shape, used on
        ``S``): a prescribed liquid-argon-side flux balance instead of zero,
        ``L_lar(V) = g``; negative ``g`` makes the surface repel electrons.  Returns ``(V, q,
        iterations, relative residual)`` with ``q`` the free charge each node
        then carries (from its full flux balance; zero off ``S``)."""
        self._lar_coefficients()
        zero = torch.zeros(self.shape, device=self.dev, dtype=self.dt)
        free = self.free
        S = S & free

        def Lm(v):
            return torch.where(S, self.L_lar(v), self.L(v))
        dL = self.cxL + torch.roll(self.cxL, 1, 1) + self.czL + torch.roll(self.czL, 1, 2)
        dL[:-1] += self.cyL
        dL[1:] += self.cyL
        Minv = torch.where(S, 1.0 / dL.clamp_min(1e-30), self.Minv)
        b = torch.where(free, -Lm(torch.where(self.fixed, self.val, zero)), zero)
        if g is not None:
            b = b + torch.where(S, g, zero)
        A = lambda v: torch.where(free, Lm(torch.where(free, v, zero)), zero)  # noqa: E731
        x = zero.clone() if x0 is None else torch.where(free, x0, zero)
        r = b - A(x)
        rh = r.clone()
        rho = alpha = omega = torch.tensor(1.0, device=self.dev, dtype=self.dt)
        v = zero.clone()
        p = zero.clone()
        b2 = float((b * b).sum().sqrt()) or 1.0
        rn = float((r * r).sum().sqrt())
        it = 0
        if rn >= tol * b2:
            for it in range(1, maxit + 1):
                rho_new = (rh * r).sum()
                beta = (rho_new / rho) * (alpha / omega)
                p = r + beta * (p - omega * v)
                ph = Minv * p
                v = A(ph)
                alpha = rho_new / (rh * v).sum()
                s_ = r - alpha * v
                sh = Minv * s_
                t = A(sh)
                omega = (t * s_).sum() / (t * t).sum()
                x += alpha * ph + omega * sh
                r = s_ - omega * t
                rho = rho_new
                if it % 25 == 0:
                    rn = float((r * r).sum().sqrt())
                    if log and it % 1000 == 0:
                        log(f"bicgstab {it} |r|/|b| {rn / b2:.2e}")
                    if rn < tol * b2:
                        break
        V = torch.where(free, x, self.val)
        q = torch.where(S, self.L(V), zero)         # sum_Q F_PQ = -q, and L(V) = -sum_Q F_PQ
        return V, q, it, rn / b2

    def solution(self, V, iterations=0, rel_residual=0.0):
        return FVSolution(self.problem, self.medium, self.theta, self.Lx, self.Lz, self.hx, self.hz, self.y,
                          V, iterations, rel_residual)


def solve(problem: str, medium: str = "fr4", h: float = 0.05, n_strips: int | None = None,
          device="cuda:0", dtype=torch.float64, tol: float = 1e-8, maxit: int = 200000,
          y_fine: float = 20.0, log=None, potentials: dict | None = None,
          v_hi: float | None = None, geom: str = "fr4", z0: float = 0.0) -> FVSolution:
    """One solution.  ``potentials``: drift problem only, the potential of
    each layer by name (default the nominal biases); ``v_hi``: the cathode
    face's potential."""
    pr = FVProblem(problem, medium, h, n_strips, device, dtype, y_fine, geom, z0)
    if potentials is not None or v_hi is not None:
        pr.set_values(potentials, v_hi)
    V, it, rr = pr.solve(tol=tol, maxit=maxit, log=log)
    return pr.solution(V, it, rr)


def staircase_open(geom: str, z0: float, hx: float, hz: float, nx: int, nz: int, theta: float = 0.0):
    """The board openings as a finite-volume grid sees them: a cell is open
    if its centre is (as :class:`FVProblem` assigns materials).  The sign
    comes from the cell containing the point, so that a traced electron
    enters a board's material exactly where the field has it; the size from
    the exact distance, for the tracer's step control."""
    exact = P.open_sdf(geom, z0)
    c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    to_phys = lambda a, b: (c * a + s * b, -s * a + c * b)  # noqa: E731
    xc = (np.arange(nx) + 0.5) * hx
    zc = np.full(1, z0) if nz == 1 else (np.arange(nz) + 0.5) * hz
    XC, ZC = np.meshgrid(xc, zc, indexing="ij")
    op = exact(*to_phys(XC, ZC)) < 0

    def f(x, z):
        xl, zl = c * x - s * z, s * x + c * z
        i = np.floor(xl / hx).astype(int) % nx
        k = (np.floor(zl / hz).astype(int) % nz) if nz > 1 else np.zeros_like(i)
        d = np.maximum(np.abs(exact(x, z)), 1e-6)
        return np.where(op[i, k], -d, d)
    return f


def relabel_rims(label, end, h: float, geom: str = "fr4", z0: float = 0.0):
    """Electrons that enter a board's material within one grid spacing of a
    copper layer, at a point within one grid spacing of that layer's copper,
    have reached the copper: the junction of a hole wall and a copper edge
    is not resolved by the grid (the staircase cell there reaches up to h/2
    into the opening).  Returns the corrected labels."""
    label = np.asarray(label).astype(object).copy()
    m = np.flatnonzero(label == "fr4")
    if not len(m):
        return label.astype(str)
    e = np.asarray(end)[m]
    for p in P.PLANES:
        near = np.abs(e[:, 1] - p.y) < h
        if near.any():
            sd = P.layer_sdf(p, geom, z0)(e[near, 0], e[near, 2])
            k = m[near][sd < h]
            label[k] = p.name
    return label.astype(str)


class FVVolume:
    """Potential and field of an :class:`FVSolution` for the electron tracer
    (the interface of :class:`firep.strips.Volume`): trilinear interpolation
    of the nodal potential and of its centred differences (across), and the
    layer-wise derivative of the potential (in y; see :meth:`field`)."""

    def __init__(self, sol: FVSolution, dtype=torch.float32):
        self.sol = sol
        V = sol.V
        dev = V.device
        self.dev, self.dt = dev, torch.float64
        y = torch.as_tensor(sol.y, device=dev, dtype=torch.float64)
        self.ys = y
        # field in the local frame by centred differences (one-sided in y at the ends)
        Exl = -(torch.roll(V, -1, 1) - torch.roll(V, 1, 1)) / (2 * sol.hx)
        Ezl = -(torch.roll(V, -1, 2) - torch.roll(V, 1, 2)) / (2 * sol.hz)
        Ey = torch.zeros_like(V)
        dyy = (y[2:] - y[:-2])[:, None, None]
        Ey[1:-1] = -(V[2:] - V[:-2]) / dyy
        Ey[0] = -(V[1] - V[0]) / (y[1] - y[0])
        Ey[-1] = -(V[-1] - V[-2]) / (y[-1] - y[-2])
        c, s = math.cos(math.radians(sol.theta)), math.sin(math.radians(sol.theta))
        Ex, Ez = c * Exl + s * Ezl, -s * Exl + c * Ezl          # back to physical
        self.V = V.to(dtype)
        self.E = torch.stack((Ex, Ey, Ez), -1).to(dtype)

    def _locate(self, xyz):
        s = self.sol
        c, sn = math.cos(math.radians(s.theta)), math.sin(math.radians(s.theta))
        xl = c * xyz[:, 0] - sn * xyz[:, 2]
        zl = sn * xyz[:, 0] + c * xyz[:, 2]
        nx, nz = self.V.shape[1], self.V.shape[2]
        fx = torch.remainder(xl / s.hx, nx)
        fz = torch.remainder(zl / s.hz, nz)
        i0, k0 = torch.floor(fx).long(), torch.floor(fz).long()
        a, b = fx - i0, fz - k0
        y = xyz[:, 1].clamp(self.ys[0], self.ys[-1])
        j0 = torch.searchsorted(self.ys, y, right=True).clamp(1, len(self.ys) - 1) - 1
        g = (y - self.ys[j0]) / (self.ys[j0 + 1] - self.ys[j0])
        return i0 % nx, (i0 + 1) % nx, k0 % nz, (k0 + 1) % nz, j0, a, b, g

    def _interp(self, T, xyz):
        i0, i1, k0, k1, j, a, b, g = self._locate(xyz)
        shape = (-1,) + (1,) * (T.dim() - 3)
        a, b, g = (v.to(T.dtype).view(shape) for v in (a, b, g))
        out = 0
        for jj, wj in ((j, 1 - g), (j + 1, g)):
            out = out + wj * ((1 - a) * ((1 - b) * T[jj, i0, k0] + b * T[jj, i0, k1])
                              + a * ((1 - b) * T[jj, i1, k0] + b * T[jj, i1, k1]))
        return out

    def potential(self, xyz):
        return self._interp(self.V, xyz)

    def field(self, xyz):
        """``E``: the transverse components interpolated from centred
        differences; ``E_y`` the derivative of the interpolated potential
        within each grid layer, ``-(V_{j+1} - V_j)/dy`` (bilinear across).  A
        centred difference at a copper plane's nodes would average the fields
        on its two sides, which differ in sign where electrons land on the
        plane's underside, and leave a spurious null below it."""
        i0, i1, k0, k1, j, a, b, g = self._locate(xyz)
        E = self._interp(self.E, xyz)
        T = self.V
        a, b = a.to(T.dtype), b.to(T.dtype)

        def plane(jj):
            return ((1 - a) * ((1 - b) * T[jj, i0, k0] + b * T[jj, i0, k1])
                    + a * ((1 - b) * T[jj, i1, k0] + b * T[jj, i1, k1]))
        dy = (self.ys[j + 1] - self.ys[j]).to(T.dtype)
        Ey = -(plane(j + 1) - plane(j)) / dy
        return torch.cat((E[:, :1], Ey[:, None].to(E.dtype), E[:, 2:]), 1)
