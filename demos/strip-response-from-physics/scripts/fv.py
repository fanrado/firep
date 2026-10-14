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


def solve(problem: str, medium: str = "fr4", h: float = 0.05, n_strips: int | None = None,
          device="cuda:0", dtype=torch.float64, tol: float = 1e-8, maxit: int = 200000,
          y_fine: float = 20.0, log=None) -> FVSolution:
    if problem != "drift" and n_strips is None:
        n_strips = P.N_WEIGHT[problem]
    Lx, Lz = P.cell_size("fr4", problem, n_strips)
    th = P.frame_angle(problem)
    nx = int(round(Lx / h))
    nz = max(1, int(round(Lz / h)))
    hx, hz = Lx / nx, Lz / nz
    y = y_grid(h, y_fine)
    ny = len(y)
    xl = np.arange(nx) * hx
    zl = np.arange(nz) * hz
    c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
    to_phys = lambda a, b: (c * a + s * b, -s * a + c * b)  # noqa: E731
    # cell permittivities (ny-1, nx, nz) at cell centres
    XC, ZC = np.meshgrid(xl + hx / 2, zl + hz / 2, indexing="ij")
    hole = P.hole_distance(*to_phys(XC, ZC)) < P.R_HOLE
    yc = 0.5 * (y[1:] + y[:-1])
    eps = np.full((ny - 1, nx, nz), P.EPS_LAR, dtype=np.float32)
    if medium in ("fr4", "fr4solid"):
        for b0, b1 in P.BOARDS:
            inb = (yc > b0) & (yc < b1)
            eps[inb] = (np.where(hole, P.EPS_LAR, P.EPS_FR4) if medium == "fr4"
                        else np.full(hole.shape, P.EPS_FR4))[None]
    T = lambda a: torch.as_tensor(a, device=device, dtype=dtype)  # noqa: E731
    E = T(eps)
    dyf = T(np.diff(y))[:, None, None]                     # (ny-1) spacing of y faces
    # control-volume heights of nodes
    dyc = np.zeros(ny)
    dyc[1:-1] = 0.5 * (y[2:] - y[:-2])
    dyc[0], dyc[-1] = 0.5 * (y[1] - y[0]), 0.5 * (y[-1] - y[-2])
    dyc = T(dyc)[:, None, None]
    # face coefficients (all multiplied by the control volume / area so the
    # operator is symmetric): x faces between nodes i, i+1 at a node row j:
    # the four cells around the face, weighted by their heights.
    Ep = torch.cat((E[:1], E, E[-1:]), 0)                  # pad in y
    dyp = torch.cat((dyf[:1], dyf, dyf[-1:]), 0)
    lower, upper = Ep[:-1], Ep[1:]                          # cells below and above node j
    hl, hu = 0.5 * dyp[:-1], 0.5 * dyp[1:]
    hl[0], hu[-1] = 0.0, 0.0
    ex = (hl * (lower + torch.roll(lower, 1, 2)) + hu * (upper + torch.roll(upper, 1, 2))) / 2  # face i+1/2: cells k-1/2, k+1/2
    ez = (hl * (lower + torch.roll(lower, 1, 1)) + hu * (upper + torch.roll(upper, 1, 1))) / 2
    ey = 0.25 * (E + torch.roll(E, 1, 1) + torch.roll(E, 1, 2) + torch.roll(torch.roll(E, 1, 1), 1, 2))
    cx = ex * (hz / hx)        # (ny, nx, nz): eps * (dy dz) / dx on the face i+1/2
    cz = ez * (hx / hz)
    cy = ey * (hx * hz) / dyf  # (ny-1): eps * dx dz / dy on the face j+1/2
    del Ep, lower, upper
    fixed = torch.zeros((ny, nx, nz), dtype=torch.bool, device=device)
    val = torch.zeros((ny, nx, nz), device=device, dtype=dtype)
    fixed[0], fixed[-1] = True, True
    ylo, yhi, vlo, vhi = P.faces(problem)
    val[0], val[-1] = vlo, vhi
    XN, ZN = np.meshgrid(xl, zl, indexing="ij")
    XP, ZP = to_phys(XN, ZN)
    for p in P.PLANES:
        j = int(np.argmin(np.abs(y - p.y)))
        cu = P.sdf_full(p)(XP, ZP) < 0
        v = P.voltage_fn(p, problem, n_strips, "fr4")(XP, ZP)
        cu_t = torch.as_tensor(cu, device=device)
        fixed[j] |= cu_t
        val[j] = torch.where(cu_t, T(v), val[j])
    free = ~fixed

    def L(v):
        out = torch.zeros_like(v)
        f = cx * (torch.roll(v, -1, 1) - v)
        out -= f - torch.roll(f, 1, 1)
        f = cz * (torch.roll(v, -1, 2) - v)
        out -= f - torch.roll(f, 1, 2)
        f = cy * (v[1:] - v[:-1])
        out[:-1] -= f
        out[1:] += f
        return out

    diag = cx + torch.roll(cx, 1, 1) + cz + torch.roll(cz, 1, 2)
    diag[:-1] += cy
    diag[1:] += cy
    zero = torch.zeros_like(val)
    b = torch.where(free, -L(torch.where(fixed, val, zero)), zero)
    Ax = lambda v: torch.where(free, L(torch.where(free, v, zero)), zero)  # noqa: E731
    Minv = torch.where(free, 1.0 / diag, zero)
    u = zero.clone()
    r = b.clone()
    zz = Minv * r
    pv = zz.clone()
    rz = (r * zz).sum()
    b2 = float((b * b).sum().sqrt())
    rn = b2
    it = 0
    for it in range(1, maxit + 1):
        q = Ax(pv)
        alpha = rz / (pv * q).sum()
        u += alpha * pv
        r -= alpha * q
        if it % 50 == 0:
            rn = float((r * r).sum().sqrt())
            if log and it % 2000 == 0:
                log(f"cg {it} |r|/|b| {rn / b2:.2e}")
            if rn < tol * b2:
                break
        zz = Minv * r
        rz_new = (r * zz).sum()
        pv = zz + (rz_new / rz) * pv
        rz = rz_new
    V = torch.where(free, u, val)
    return FVSolution(problem, medium, th, Lx, Lz, hx, hz, y, V, it, rn / b2)


class FVVolume:
    """Potential and field of an :class:`FVSolution` for the electron tracer
    (the interface of :class:`firep.strips.Volume`): trilinear interpolation
    of the nodal potential and of its centred differences."""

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
        return self._interp(self.E, xyz)
