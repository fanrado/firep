"""Strip-and-hole anodes (DUNE vertical drift): the analytic part of the
potential as spectral single layers on a periodic cell.

The anode is a stack of thin copper layers at fixed heights ``y``: strips
(possibly perforated) and a perforated shield plane, between a grounded face
at ``y_lo`` and the cathode face at ``y_hi`` (both Dirichlet).  The medium may
be uniform or layered (insulating boards between copper layers).  Every
source is a planar *sheet* at some height; a sheet whose transverse density
is ``exp(i k . r)`` has the potential ``g_kappa(y, y') exp(i k . r)``, with
``g`` the one-dimensional Green's function of the slab and ``kappa = |k|``.

The cell
--------
The transverse plane is periodic on a lattice with cell vectors ``e1, e2``
(in ``(x, z)``, mm).  Quantities are sampled on an ``n1 x n2`` grid in the
fractional coordinates ``(s, t)``, ``r = s e1 + t e2``, so one FFT gives the
coefficients of the reciprocal-lattice modes ``k = 2 pi (m b1 + n b2)``,
``b_i . e_j = delta_ij``.  A 2D model is the same code with ``n2 = 1``.

The sheets
----------
Each sheet's density is ``sigma = w(r) u(r)``: a fixed weight ``w`` on the
fine grid times a smooth field ``u`` given by its values on a coarse periodic
grid (piecewise-linear interpolation).  Three kinds:

* ``copper``: a copper layer.  ``w = 1/sqrt(d)`` (cell-averaged), ``d`` the
  distance to the copper outline, so strip edges and hole rims carry the
  thin-conductor singularity.  Rows: the potential equals the copper's
  voltage on every copper node.
* ``cap`` and ``wall``: bound charge where a hole crosses an insulating
  board.  The layered Green's function puts the board's permittivity inside
  the holes too; the truth (liquid argon there) differs from it by the
  equivalent source ``-(eps_hole - eps_board) dV/dn`` on the hole's boundary,
  ``n`` its outward normal, ``dV/dn`` taken just inside.  The caps are the
  hole disks on the board faces (planar, in the copper layer's plane); the
  wall is represented by ring sheets at Gauss-Legendre heights through the
  board.  Rows: that relation, at nodes just inside the hole.

The fit
-------
All rows together form a linear least-squares problem in the coarse values,
solved matrix-free: the design is one FFT per sheet and a mode-wise product
per pair of sheets, and its adjoint the same in reverse (``g`` is real and
even in ``k``).  Conjugate gradients on the normal equations (CGLS).

Everything is torch on one device; nothing in the module depends on which.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch


# --------------------------------------------------------------------------
# Green's functions of the slab
# --------------------------------------------------------------------------


def slab_green(kappa: torch.Tensor, y, yp: float, ylo: float, yhi: float, deriv: bool = False):
    """Uniform medium (unit permittivity) between grounded faces at ``ylo``
    and ``yhi``: ``g = sinh k(y< - ylo) sinh k(yhi - y>) / (k sinh k H)``,
    written with decaying exponentials; ``kappa -> 0`` gives
    ``(y< - ylo)(yhi - y>)/H``.  With ``deriv`` also ``dg/dy``."""
    H = yhi - ylo
    y = torch.as_tensor(y, dtype=kappa.dtype, device=kappa.device)
    above = y > yp
    A = torch.where(above, torch.full_like(y, yp - ylo), y - ylo)
    B = torch.where(above, yhi - y, torch.full_like(y, yhi - yp))
    ady = (y - yp).abs()
    small = kappa < 1e-12
    k = torch.where(small, torch.ones_like(kappa), kappa)
    e1 = torch.exp(-k * ady)
    oA = -torch.expm1(-2.0 * k * A)
    oB = -torch.expm1(-2.0 * k * B)
    oH = -torch.expm1(-2.0 * k * H)
    g = torch.where(small, A * B / H, e1 * oA * oB / (2.0 * k * oH))
    if not deriv:
        return g
    pA, pB = 2.0 - oA, 2.0 - oB
    dg = torch.where(above, -e1 * oA * pB, e1 * pA * oB) / (2.0 * oH)
    dg0 = torch.where(above, -A / H, B / H)
    return g, torch.where(small, dg0, dg)


class Green:
    """The slab's Green's function for ``-d/dy(eps dV/dy) + eps kappa^2 V =
    delta(y - y')`` with ``V = 0`` on both faces, and the source-free ramp.

    ``interfaces``: heights where the permittivity changes; ``eps``: the
    permittivity of each region from the bottom (one more than interfaces).
    With no interfaces this is the uniform slab of :func:`slab_green` divided
    by ``eps``.

    For a layered slab the two homogeneous solutions, ``phi_lo`` (zero at the
    bottom) and ``phi_hi`` (zero at the top), are carried through the layers
    as ``log phi`` and the normalised log-derivative ``psi = phi'/(kappa phi)``:
    in a layer ``psi`` evolves through ``tanh`` and ``log phi`` gains
    ``kappa dy + log((1 + psi)/2 + (1 - psi)/2 exp(-2 kappa dy))``; at an
    interface ``phi`` and ``eps phi'`` are continuous.  Then
    ``g(y, y') = phi_lo(y<) phi_hi(y>) / (eps kappa phi_lo phi_hi (psi_lo - psi_hi))``
    with the denominator taken at ``y'`` (it is the same everywhere).  Nothing
    overflows at any ``kappa``.
    """

    def __init__(self, ylo: float, yhi: float, interfaces=(), eps=(1.0,)):
        self.ylo, self.yhi = float(ylo), float(yhi)
        self.ifc = [float(v) for v in interfaces]
        self.eps = [float(v) for v in eps]
        assert len(self.eps) == len(self.ifc) + 1
        self.bounds = [self.ylo] + self.ifc + [self.yhi]
        self.uniform = len(self.ifc) == 0
        # resistance R(y) = int_ylo^y dy/eps at the region bounds
        self.Rb = [0.0]
        for i in range(len(self.eps)):
            self.Rb.append(self.Rb[-1] + (self.bounds[i + 1] - self.bounds[i]) / self.eps[i])
        self._cache = {}

    # -- helpers ---------------------------------------------------------------

    def region(self, y, side: int = 0):
        """Index of the region of each ``y`` (tensor).  On an interface,
        ``side`` > 0 picks the region above, < 0 below, 0 above."""
        r = torch.zeros_like(y, dtype=torch.long)
        for yi in self.ifc:
            r = r + ((y > yi) | ((y == yi) & (side >= 0))).long()
        return r

    def eps_at(self, y, side: int = 0):
        e = torch.as_tensor(self.eps, device=y.device, dtype=y.dtype)
        return e[self.region(y, side)]

    def R(self, y):
        """``int_ylo^y dy/eps``."""
        out = torch.zeros_like(y)
        for i in range(len(self.eps)):
            lo, hi = self.bounds[i], self.bounds[i + 1]
            seg = (y.clamp(lo, hi) - lo) / self.eps[i]
            out = out + seg
        return out

    def ramp(self, y, vlo: float, vhi: float, side: int = 0, deriv: bool = False):
        """The source-free potential with ``vlo``, ``vhi`` on the faces (piecewise
        linear, ``eps dV/dy`` constant).  With ``deriv`` its slope."""
        y = torch.as_tensor(y, dtype=torch.float64) if not torch.is_tensor(y) else y
        Rt = self.Rb[-1]
        if deriv:
            return (vhi - vlo) / Rt / self.eps_at(y, side)
        return vlo + (vhi - vlo) * self.R(y) / Rt

    def _tables(self, kappa: torch.Tensor):
        """Per interface: ``log phi`` and ``psi`` of the two solutions (cached
        by the identity of ``kappa``)."""
        key = (kappa.data_ptr(), tuple(kappa.shape))
        if key in self._cache:
            return self._cache[key]
        k = torch.where(kappa < 1e-12, torch.ones_like(kappa), kappa)
        nb = len(self.bounds)
        lo_log = [None] * nb
        lo_psi = [None] * nb     # psi just below each bound (from the region beneath)
        hi_log = [None] * nb
        hi_chi = [None] * nb     # chi = -psi_hi just above each bound
        # upward from the bottom: in region 0, phi = sinh(k (y - ylo))
        for i in range(1, nb):
            dy = self.bounds[i] - self.bounds[i - 1]
            if i == 1:
                e2 = torch.exp(-2 * k * dy)
                lo_log[i] = k * dy + torch.log((1 - e2) / 2)
                lo_psi[i] = (1 + e2) / (1 - e2)
            else:
                p0 = lo_psi[i - 1] * self.eps[i - 2] / self.eps[i - 1]   # across bound i-1
                lo_log[i], lo_psi[i] = _advance(lo_log[i - 1], p0, k, dy)
        # downward from the top: in the top region, phi = sinh(k (yhi - y))
        for i in range(nb - 2, -1, -1):
            dy = self.bounds[i + 1] - self.bounds[i]
            if i == nb - 2:
                e2 = torch.exp(-2 * k * dy)
                hi_log[i] = k * dy + torch.log((1 - e2) / 2)
                hi_chi[i] = (1 + e2) / (1 - e2)
            else:
                c0 = hi_chi[i + 1] * self.eps[i + 1] / self.eps[i]
                hi_log[i], hi_chi[i] = _advance(hi_log[i + 1], c0, k, dy)
        out = (lo_log, lo_psi, hi_log, hi_chi)
        self._cache = {key: out}
        return out

    def _solutions(self, kappa, y, side: int = 0):
        """``log phi_lo, psi_lo, log phi_hi, chi_hi`` at heights ``y``
        (broadcasting against ``kappa``), each from the region of ``y``."""
        lo_log, lo_psi, hi_log, hi_chi = self._tables(kappa)
        k = torch.where(kappa < 1e-12, torch.ones_like(kappa), kappa)
        reg = self.region(y, side)
        L1 = P1 = L2 = C2 = None
        for r in range(len(self.eps)):
            b0, b1 = self.bounds[r], self.bounds[r + 1]
            sel = reg == r
            # upward from the region's bottom bound
            d0 = (y - b0).clamp_min(0)
            if r == 0:
                e2 = torch.exp(-2 * k * d0)
                l1 = k * d0 + torch.log(((1 - e2) / 2).clamp_min(1e-300))
                p1 = (1 + e2) / (1 - e2).clamp_min(1e-300)
            else:
                p0 = lo_psi[r] * self.eps[r - 1] / self.eps[r]
                l1, p1 = _advance(lo_log[r], p0, k, d0)
            # downward from the region's top bound
            d1 = (b1 - y).clamp_min(0)
            if r == len(self.eps) - 1:
                e2 = torch.exp(-2 * k * d1)
                l2 = k * d1 + torch.log(((1 - e2) / 2).clamp_min(1e-300))
                c2 = (1 + e2) / (1 - e2).clamp_min(1e-300)
            else:
                c0 = hi_chi[r + 1] * self.eps[r + 1] / self.eps[r]
                l2, c2 = _advance(hi_log[r + 1], c0, k, d1)
            if L1 is None:
                L1, P1, L2, C2 = (torch.zeros_like(l1) for _ in range(4))
            L1 = torch.where(sel, l1, L1)
            P1 = torch.where(sel, p1, P1)
            L2 = torch.where(sel, l2, L2)
            C2 = torch.where(sel, c2, C2)
        return L1, P1, L2, C2

    # -- the Green's function --------------------------------------------------

    def g(self, kappa: torch.Tensor, y, yp: float, deriv: bool = False, side: int = 0):
        """``g(kappa; y, y')`` (and ``dg/dy`` with ``deriv``; at an interface
        ``side`` chooses the region the derivative is taken in)."""
        y = torch.as_tensor(y, dtype=kappa.dtype, device=kappa.device)
        if self.uniform:
            e = self.eps[0]
            out = slab_green(kappa, y, yp, self.ylo, self.yhi, deriv)
            return (out[0] / e, out[1] / e) if deriv else out / e
        ypt = torch.full_like(y, float(yp))
        k = torch.where(kappa < 1e-12, torch.ones_like(kappa), kappa)
        L1y, P1y, L2y, C2y = self._solutions(kappa, y, side)
        L1p, P1p, L2p, C2p = self._solutions(kappa, ypt, -1)
        epsp = self.eps_at(ypt, -1)
        below = y <= ypt
        expo = torch.where(below, L1y - L1p, L2y - L2p)
        g = torch.exp(expo) / (epsp * k * (P1p + C2p))
        # kappa -> 0: R(y<) (Rt - R(y>)) / Rt
        Ry, Rp, Rt = self.R(y), self.R(ypt), self.Rb[-1]
        g0 = torch.where(below, Ry * (Rt - Rp), Rp * (Rt - Ry)) / Rt
        small = kappa < 1e-12
        gg = torch.where(small, g0, g)
        if not deriv:
            return gg
        ey = self.eps_at(y, side)
        dg = torch.where(below, g * k * P1y, -g * k * C2y)
        dg0 = torch.where(below, (Rt - Rp), -Rp) / Rt / ey
        return gg, torch.where(small, dg0, dg)


def _advance(logphi, psi0, k, dy):
    """Carry ``log phi`` and ``psi`` up a homogeneous layer by ``dy``."""
    e2 = torch.exp(-2 * k * dy)
    th = (1 - e2) / (1 + e2)
    lg = logphi + k * dy + torch.log(((1 + psi0) / 2 + (1 - psi0) / 2 * e2).clamp_min(1e-300))
    ps = (psi0 + th) / (1 + psi0 * th)
    return lg, ps


# --------------------------------------------------------------------------
# the periodic cell
# --------------------------------------------------------------------------


@dataclass
class Cell:
    """A periodic transverse cell: ``e1, e2`` in ``(x, z)`` mm, sampled on an
    ``n1 x n2`` grid of fractional coordinates.  ``n2 = 1`` is a 2D model."""

    e1: tuple
    e2: tuple
    n1: int
    n2: int

    def __post_init__(self):
        E = np.array([self.e1, self.e2], float)
        self.E = E
        self.Binv = np.linalg.inv(E).T            # rows b1, b2: b_i . e_j = delta_ij
        self.area = abs(np.linalg.det(E))

    @property
    def h(self) -> float:
        if self.n2 > 1:
            return math.sqrt(self.area / (self.n1 * self.n2))
        return math.hypot(*self.e1) / self.n1

    def points(self):
        s = np.arange(self.n1) / self.n1
        t = np.arange(self.n2) / self.n2
        S, T = np.meshgrid(s, t, indexing="ij")
        return S * self.E[0, 0] + T * self.E[1, 0], S * self.E[0, 1] + T * self.E[1, 1]

    def wavevectors(self, device, dtype):
        m = torch.fft.fftfreq(self.n1, d=1.0 / self.n1, device=device).to(dtype)
        n = torch.fft.fftfreq(self.n2, d=1.0 / self.n2, device=device).to(dtype)
        M, N = torch.meshgrid(m, n, indexing="ij")
        b = torch.as_tensor(self.Binv, device=device, dtype=dtype)
        kx = 2 * math.pi * (M * b[0, 0] + N * b[1, 0])
        kz = 2 * math.pi * (M * b[0, 1] + N * b[1, 1])
        return kx, kz, torch.sqrt(kx * kx + kz * kz)


# --------------------------------------------------------------------------
# sheets
# --------------------------------------------------------------------------


@dataclass
class Layer:
    """A copper layer: height, signed distance (negative in the copper) and
    the voltage of each copper point.  Both functions are numpy in, out."""

    name: str
    y: float
    sdf: Callable
    voltage: Callable


@dataclass
class Sheet:
    """A planar source and the rows it contributes (see the module notes).

    ``w``: fine-grid density weight; ``rows``: fine-grid mask of row nodes;
    ``kind``: "V" (potential rows, ``target`` grid) or "flux" (bound-charge
    rows); for flux rows ``self_w`` multiplies the sheet's own ``u`` at the
    node, ``de`` is ``eps_hole - eps_board``, and the normal derivative is
    ``nsign dV/dy`` at ``y_eval`` (caps) or ``nx dV/dx + nz dV/dz`` at the
    sheet's height (walls).  ``scale`` (mm) weights flux rows against
    potential rows."""

    name: str
    y: float
    w: torch.Tensor
    rows: torch.Tensor
    kind: str = "V"
    target: torch.Tensor | None = None
    self_w: torch.Tensor | None = None
    de: float = 0.0
    y_eval: float | None = None
    eval_side: int = 0
    nsign: float = 0.0
    nx: torch.Tensor | None = None
    nz: torch.Tensor | None = None
    scale: float = 1.0
    support: torch.Tensor | None = None   # nodes the coarse field must reach (default: w > 0 or rows)
    # walls: rows on the ring nodes, the radial field taken at points inside
    # the hole by bilinear interpolation of the in-plane gradient
    interp_idx: torch.Tensor | None = None   # (M, 4) flat grid indices
    interp_w: torch.Tensor | None = None     # (M, 4) weights
    row_idx: torch.Tensor | None = None      # (M,) flat indices of the row nodes


def edge_weight(sd: np.ndarray, h: float) -> np.ndarray:
    """The edge factor ``1/sqrt(d)`` averaged over each node's cell, across the
    edge: a node at signed distance ``sd`` (negative inside) covers depths
    ``[-sd - h/2, -sd + h/2]``, of which the part inside contributes
    ``(2/h)(sqrt(b) - sqrt(a))``.  Nodes the edge passes through get the share
    of their cell that is inside, so the sampled density carries the right
    charge near every edge whatever the grid."""
    a = np.maximum(-sd - 0.5 * h, 0.0)
    b = np.maximum(-sd + 0.5 * h, 0.0)
    return (2.0 / h) * (np.sqrt(b) - np.sqrt(a))


class Interp:
    """Periodic piecewise-linear interpolation from a coarse ``(c1, c2)`` grid
    to the fine ``(n1, n2)`` grid, applied by indexing (never stored as a
    matrix), with its transpose.  ``square`` uses the squared weights (for
    column energies)."""

    def __init__(self, n_fine: tuple, n_coarse: tuple, device, dtype):
        self.axes = []
        for n, c in zip(n_fine, n_coarse):
            if c == 1:
                self.axes.append(None)
                continue
            s = np.arange(n) / n * c
            i0 = np.floor(s).astype(int)
            f = s - i0
            self.axes.append((torch.as_tensor(i0 % c, device=device), torch.as_tensor((i0 + 1) % c, device=device),
                              torch.as_tensor(1 - f, device=device, dtype=dtype),
                              torch.as_tensor(f, device=device, dtype=dtype), c))
        self.n_fine, self.n_coarse = n_fine, n_coarse

    def up(self, u, square=False):
        out = u
        for ax, a in enumerate(self.axes):
            if a is None:
                out = out.expand(*[self.n_fine[k] if k == ax else out.shape[k] for k in range(2)]) \
                    if out.shape[ax] == 1 else out
                continue
            i0, i1, w0, w1, _ = a
            if square:
                w0, w1 = w0 * w0, w1 * w1
            shape = [1, 1]
            shape[ax] = -1
            out = w0.view(shape) * out.index_select(ax, i0) + w1.view(shape) * out.index_select(ax, i1)
        return out

    def down(self, f, square=False):
        out = f
        for ax, a in enumerate(self.axes):
            if a is None:
                out = out.sum(ax, keepdim=True) if self.n_coarse[ax] == 1 and out.shape[ax] != 1 else out
                continue
            i0, i1, w0, w1, c = a
            if square:
                w0, w1 = w0 * w0, w1 * w1
            shape = [1, 1]
            shape[ax] = -1
            new_shape = list(out.shape)
            new_shape[ax] = c
            acc = torch.zeros(new_shape, device=out.device, dtype=out.dtype)
            acc.index_add_(ax, i0, w0.view(shape) * out)
            acc.index_add_(ax, i1, w1.view(shape) * out)
            out = acc
        return out


def periodic_linear(n_fine: int, n_coarse: int) -> np.ndarray:
    """``(n_fine, n_coarse)`` periodic piecewise-linear interpolation matrix."""
    if n_coarse == 1:
        return np.ones((n_fine, 1))
    s = np.arange(n_fine) / n_fine * n_coarse
    i0 = np.floor(s).astype(int)
    f = s - i0
    B = np.zeros((n_fine, n_coarse))
    B[np.arange(n_fine), i0 % n_coarse] += 1 - f
    B[np.arange(n_fine), (i0 + 1) % n_coarse] += f
    return B


def copper_sheet(layer: Layer, cell: Cell, device, dtype) -> Sheet:
    x, z = cell.points()
    sd = layer.sdf(x, z)
    cu = sd < 0
    T = lambda a: torch.as_tensor(a, device=device, dtype=dtype)  # noqa: E731
    return Sheet(layer.name, layer.y, T(edge_weight(sd, cell.h)), torch.as_tensor(cu, device=device),
                 "V", T(np.where(cu, layer.voltage(x, z), 0.0)))


def hole_sheets(cell: Cell, boards, centres_fn, radius: float, eps_board: float, eps_hole: float,
                n_wall: int = 8, delta: float | None = None, scale: float = 0.5,
                device="cpu", dtype=torch.float64) -> list[Sheet]:
    """Bound-charge sheets of the holes through insulating ``boards``
    ``[(y0, y1), ...]``: a cap on each face and ``n_wall`` ring sheets at
    Gauss-Legendre heights through each board.

    ``centres_fn(x, z)`` returns ``(distance, cx, cz)``: the distance to the
    nearest hole centre and that centre (numpy).  ``delta`` is how far inside
    the hole the normal field is taken (default two grid spacings)."""
    h = cell.h
    delta = 2 * h if delta is None else delta
    x, z = cell.points()
    rho, cx, cz = centres_fn(x, z)
    T = lambda a: torch.as_tensor(a, device=device, dtype=dtype)  # noqa: E731
    de = eps_hole - eps_board
    sheets = []
    hole_sd = rho - radius                       # negative inside a hole
    inside = hole_sd < 0
    for bi, (y0, y1) in enumerate(boards):
        # caps: bottom face (outward normal -y, inside is y0 + delta), top (+y, y1 - delta)
        for y_face, nsign, y_eval in ((y0, -1.0, y0 + delta), (y1, 1.0, y1 - delta)):
            # the bound charge lives only on nodes inside the hole, and every
            # such node has a row (none of it is left free); the rim of the
            # copper is the edge of the cap, hence the edge factor
            w = np.where(inside, edge_weight(hole_sd, h), 0.0)
            sheets.append(Sheet(f"cap{bi}{'b' if nsign < 0 else 't'}", y_face, T(w),
                                torch.as_tensor(inside, device=device), "flux",
                                self_w=T(w), de=de, y_eval=y_eval, eval_side=0, nsign=nsign,
                                scale=scale))
        # wall rings: density s(theta) on a ring of width 2h at radius R; the
        # rows sit on the ring nodes themselves, with the radial field taken
        # at the point delta inside the hole along the same radius
        gl, gw = np.polynomial.legendre.leggauss(n_wall)
        ring = np.abs(rho - radius) < h
        with np.errstate(invalid="ignore", divide="ignore"):
            nx = np.where(rho > 0, (x - cx) / rho, 0.0)
            nz = np.where(rho > 0, (z - cz) / rho, 0.0)
        ii = np.flatnonzero(ring.ravel())
        px = cx.ravel()[ii] + (radius - delta) * nx.ravel()[ii]
        pz = cz.ravel()[ii] + (radius - delta) * nz.ravel()[ii]
        s_, t_ = (px * cell.Binv[0, 0] + pz * cell.Binv[0, 1], px * cell.Binv[1, 0] + pz * cell.Binv[1, 1])
        fs, ft = np.mod(s_, 1.0) * cell.n1, np.mod(t_, 1.0) * cell.n2
        i0, j0 = np.floor(fs).astype(int), np.floor(ft).astype(int)
        a, b = fs - i0, ft - j0
        i1, j1 = (i0 + 1) % cell.n1, (j0 + 1) % cell.n2
        i0, j0 = i0 % cell.n1, j0 % cell.n2
        idx = np.stack([i0 * cell.n2 + j0, i0 * cell.n2 + j1, i1 * cell.n2 + j0, i1 * cell.n2 + j1], 1)
        wts = np.stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b], 1)
        for q, (t, wq) in enumerate(zip(gl, gw)):
            yq = 0.5 * (y0 + y1) + 0.5 * (y1 - y0) * t
            Wq = 0.5 * (y1 - y0) * wq
            sheets.append(Sheet(f"wall{bi}.{q}", yq, T(np.where(ring, Wq / (2 * h), 0.0)),
                                torch.as_tensor(ring, device=device), "flux",
                                self_w=T(np.ones_like(rho)), de=de, nx=T(nx), nz=T(nz), scale=scale,
                                interp_idx=torch.as_tensor(idx, device=device),
                                interp_w=T(wts), row_idx=torch.as_tensor(ii, device=device)))
    return sheets


# --------------------------------------------------------------------------
# the solver
# --------------------------------------------------------------------------


@dataclass
class FitResult:
    iterations: int
    residual_rms: float          # RMS of the copper potential rows [V]
    flux_rms: float              # RMS of the bound-charge rows (scaled, V)
    history: list = field(default_factory=list)


class SheetStack:
    """Sheets in a periodic cell between faces at ``green.ylo`` (potential
    ``v_lo``) and ``green.yhi`` (``v_hi``).  ``coarse``: the coarse grid
    ``(c1, c2)`` of the smooth density factor."""

    def __init__(self, cell: Cell, layers: list[Layer], green: Green, v_lo: float, v_hi: float,
                 coarse: tuple[int, int], extra: list[Sheet] = (), device="cpu",
                 dtype=torch.float64, table_dtype=None):
        self.cell, self.layers, self.green = cell, list(layers), green
        self.v_lo, self.v_hi = float(v_lo), float(v_hi)
        self.y_lo, self.y_hi = green.ylo, green.yhi
        self.dev, self.dt = torch.device(device), dtype
        self.x, self.z = cell.points()
        self.h = cell.h
        T = lambda a: torch.as_tensor(a, device=self.dev, dtype=self.dt)  # noqa: E731
        self.kx, self.kz, self.kappa = cell.wavevectors(self.dev, self.dt)
        self.sheets = [copper_sheet(L, cell, self.dev, self.dt) for L in self.layers] + list(extra)
        self.ys = [s.y for s in self.sheets]
        self.c1, self.c2 = coarse
        self.B = Interp((cell.n1, cell.n2), (self.c1, self.c2), self.dev, self.dt)
        tdt = table_dtype or dtype
        # Green's tables: for each sheet t (its rows' evaluation height) and source l
        self.G, self.dG = [], []
        for t in self.sheets:
            if t.kind == "flux" and t.y_eval is not None:
                row = [green.g(self.kappa, t.y_eval, l.y, deriv=True, side=t.eval_side)[1].to(tdt)
                       for l in self.sheets]
                self.G.append(None), self.dG.append(row)
            else:
                self.G.append([green.g(self.kappa, t.y, l.y).to(tdt) for l in self.sheets])
                self.dG.append(None)
        self.umask, self.scl = [], []
        for s in self.sheets:
            sup = s.support if s.support is not None else ((s.w > 0) | s.rows)
            touch = self.B.down(sup.to(self.dt)) > 0
            self.umask.append(touch)
            e = self.B.down(s.w ** 2, square=True)
            if s.self_w is not None:
                e = e + (s.scale ** 2) * self.B.down((s.self_w * s.rows) ** 2, square=True)
            self.scl.append(torch.where(touch, e, torch.ones_like(e)).clamp_min(1e-30))
        # ramp contributions to the rows
        self.ramp_rows = []
        for s in self.sheets:
            if s.kind == "V":
                self.ramp_rows.append(float(green.ramp(torch.tensor(s.y, dtype=torch.float64), self.v_lo, self.v_hi)))
            elif s.y_eval is not None:
                self.ramp_rows.append(s.nsign * float(green.ramp(torch.tensor(s.y_eval, dtype=torch.float64),
                                                              self.v_lo, self.v_hi, s.eval_side, deriv=True)))
            else:
                self.ramp_rows.append(0.0)
        self.u = [torch.zeros((self.c1, self.c2), device=self.dev, dtype=self.dt) for _ in self.sheets]
        self._spec = None

    # -- the design ------------------------------------------------------------

    def smooth(self, u, i):
        return self.B.up(u * self.umask[i])

    def density(self, u, i):
        return self.sheets[i].w * self.smooth(u, i)

    def apply(self, us):
        """Coarse fields -> row values (grids, zero off the rows), without the
        ramp and without targets."""
        S = [torch.fft.fft2(self.density(u, i)) for i, u in enumerate(us)]
        out = []
        for t, sh in enumerate(self.sheets):
            if sh.kind == "V":
                acc = sum(self.G[t][l] * S[l] for l in range(len(S)))
                v = torch.fft.ifft2(acc).real
            elif sh.y_eval is not None:            # cap: nsign dV/dy below/above the face
                acc = sum(self.dG[t][l] * S[l] for l in range(len(S)))
                v = sh.nsign * torch.fft.ifft2(acc).real
            else:                                   # wall: radial derivative inside the hole
                acc = sum(self.G[t][l] * S[l] for l in range(len(S)))
                gx = torch.fft.ifft2(1j * self.kx * acc).real.reshape(-1)
                gz = torch.fft.ifft2(1j * self.kz * acc).real.reshape(-1)
                nxr, nzr = sh.nx.reshape(-1)[sh.row_idx], sh.nz.reshape(-1)[sh.row_idx]
                val = (sh.interp_w * (nxr[:, None] * gx[sh.interp_idx] + nzr[:, None] * gz[sh.interp_idx])).sum(1)
                v = torch.zeros(sh.w.numel(), device=self.dev, dtype=self.dt)
                v[sh.row_idx] = val
                v = v.reshape(sh.w.shape)
            if sh.kind == "flux":
                v = sh.scale * (sh.de * v + sh.self_w * self.smooth(us[t], t))
            out.append(torch.where(sh.rows, v, torch.zeros_like(v)))
        return out

    def adjoint(self, rs):
        """The transpose of :meth:`apply`."""
        n = len(self.sheets)
        R, back_self = [], [None] * n
        for t, (sh, r) in enumerate(zip(self.sheets, rs)):
            r = torch.where(sh.rows, r, torch.zeros_like(r))
            if sh.kind == "V":
                R.append(("G", torch.fft.fft2(r)))
            elif sh.y_eval is not None:
                R.append(("dG", torch.fft.fft2(sh.scale * sh.de * sh.nsign * r)))
            else:
                rv = (sh.scale * sh.de) * r.reshape(-1)[sh.row_idx]
                nxr, nzr = sh.nx.reshape(-1)[sh.row_idx], sh.nz.reshape(-1)[sh.row_idx]
                ax = torch.zeros(r.numel(), device=self.dev, dtype=self.dt)
                az = torch.zeros(r.numel(), device=self.dev, dtype=self.dt)
                ax.index_add_(0, sh.interp_idx.reshape(-1), (sh.interp_w * (nxr * rv)[:, None]).reshape(-1))
                az.index_add_(0, sh.interp_idx.reshape(-1), (sh.interp_w * (nzr * rv)[:, None]).reshape(-1))
                a = torch.fft.fft2(ax.reshape(r.shape))
                b = torch.fft.fft2(az.reshape(r.shape))
                R.append(("G", -1j * self.kx * a - 1j * self.kz * b))
            if sh.kind == "flux":
                back_self[t] = sh.scale * sh.self_w * r
        out = []
        for l in range(n):
            acc = 0
            for t, (which, Rt) in enumerate(R):
                tab = self.G[t][l] if which == "G" else self.dG[t][l]
                acc = acc + tab * Rt
            back = torch.fft.ifft2(acc).real * self.sheets[l].w
            if back_self[l] is not None:
                back = back + back_self[l]
            out.append(self.B.down(back) * self.umask[l])
        return out

    def rhs(self):
        """Row targets minus the ramp (grids)."""
        out = []
        for sh, rr in zip(self.sheets, self.ramp_rows):
            if sh.kind == "V":
                b = sh.target - rr
            else:
                b = torch.full_like(sh.w, -sh.scale * sh.de * rr)
            out.append(torch.where(sh.rows, b, torch.zeros_like(b)))
        return out

    def residuals(self, us=None):
        us = self.u if us is None else us
        return [a - b for a, b in zip(self.apply(us), self.rhs())]

    def fit(self, iters: int = 2000, tol: float = 1e-10, log: Callable | None = None,
            log_every: int = 100, precondition: bool = True) -> FitResult:
        """CGLS on all rows, from the current coefficients.  With
        ``precondition`` the unknowns are scaled by the inverse root of each
        coarse node's row energy (a Jacobi-like scaling)."""
        dot = lambda a, b: sum((x * y).sum() for x, y in zip(a, b))  # noqa: E731
        sc = [t.rsqrt() if precondition else torch.ones_like(t) for t in self.scl]
        A = lambda v: self.apply([a * b for a, b in zip(v, sc)])  # noqa: E731
        At = lambda r: [a * b for a, b in zip(self.adjoint(r), sc)]  # noqa: E731
        u = [t / c for t, c in zip(self.u, sc)]
        r = [b - a for a, b in zip(A(u), self.rhs())]
        s = At(r)
        p = [t.clone() for t in s]
        gamma = dot(s, s)
        g0 = float(gamma)
        hist, it = [], 0
        for it in range(1, iters + 1):
            q = A(p)
            alpha = gamma / dot(q, q)
            u = [a + alpha * b for a, b in zip(u, p)]
            r = [a - alpha * b for a, b in zip(r, q)]
            s = At(r)
            gnew = dot(s, s)
            if it % log_every == 0 or it == iters:
                vr, fr = self._split_rms(r)
                hist.append((it, vr, fr))
                if log:
                    log(f"cgls {it:6d}  copper rms {vr:.4e} V  flux rms {fr:.3e}  "
                        f"|A^T r|/|A^T b| {math.sqrt(float(gnew) / g0):.2e}")
            if float(gnew) < tol * tol * g0:
                break
            p = [a + (gnew / gamma) * b for a, b in zip(s, p)]
            gamma = gnew
        self.u = [a * b for a, b in zip(u, sc)]
        self._spec = None
        vr, fr = self._split_rms(r)
        return FitResult(it, vr, fr, hist)

    def _split_rms(self, r):
        v = [x for x, sh in zip(r, self.sheets) if sh.kind == "V"]
        f = [x for x, sh in zip(r, self.sheets) if sh.kind == "flux"]
        nv = sum(int(sh.rows.sum()) for sh in self.sheets if sh.kind == "V")
        nf = sum(int(sh.rows.sum()) for sh in self.sheets if sh.kind == "flux")
        vr = math.sqrt(float(sum((x * x).sum() for x in v)) / max(nv, 1))
        fr = math.sqrt(float(sum((x * x).sum() for x in f)) / max(nf, 1)) if f else 0.0
        return vr, fr

    # -- evaluation ------------------------------------------------------------

    def spectra(self):
        if self._spec is None:
            self._spec = [torch.fft.fft2(self.density(u, i)) for i, u in enumerate(self.u)]
        return self._spec

    def plane(self, y: float, grad: bool = False, side: int = 0):
        """The potential on the whole fine grid at height ``y`` (exact for the
        sampled densities).  With ``grad`` also ``(dV/dx, dV/dy, dV/dz)``."""
        S = self.spectra()
        acc = torch.zeros_like(S[0])
        accy = torch.zeros_like(S[0]) if grad else None
        for l, Sl in enumerate(S):
            if grad:
                g, dg = self.green.g(self.kappa, y, self.ys[l], deriv=True, side=side)
                accy = accy + dg * Sl
            else:
                g = self.green.g(self.kappa, y, self.ys[l])
            acc = acc + g * Sl
        ramp = float(self.green.ramp(torch.tensor(float(y), dtype=torch.float64), self.v_lo, self.v_hi))
        V = torch.fft.ifft2(acc).real + ramp
        if not grad:
            return V
        dx = torch.fft.ifft2(1j * self.kx * acc).real
        dz = torch.fft.ifft2(1j * self.kz * acc).real
        slope = float(self.green.ramp(torch.tensor(float(y), dtype=torch.float64), self.v_lo, self.v_hi,
                                      side, deriv=True))
        dy = torch.fft.ifft2(accy).real + slope
        return V, dx, dy, dz

    def at(self, x, y, z, chunk: int | None = None, kmax: float | None = None,
           budget: int = 2 ** 25):
        """The potential at arbitrary points by direct mode sums (numpy in,
        numpy out).  ``kmax`` drops modes with ``kappa > kmax``.  Points are
        taken ``chunk`` at a time, by default as many as keep a (points x
        modes) block within ``budget`` elements."""
        S = self.spectra()
        N = self.cell.n1 * self.cell.n2
        keep = torch.ones_like(self.kappa, dtype=torch.bool) if kmax is None else self.kappa <= kmax
        kx, kz, ka = self.kx[keep], self.kz[keep], self.kappa[keep]
        if chunk is None:
            chunk = max(1, budget // max(int(keep.sum()), 1))
        Sk = [s[keep] / N for s in S]
        shp = np.broadcast(x, y, z).shape
        x, y, z = (np.array(np.broadcast_to(np.asarray(a, float), shp)).ravel() for a in (x, y, z))
        out = np.empty(len(x))
        for i in range(0, len(x), chunk):
            T = lambda a: torch.as_tensor(a[i:i + chunk], device=self.dev, dtype=self.dt)  # noqa: E731
            xs, ysv, zs = T(x), T(y), T(z)
            ph = torch.exp(1j * (xs[:, None] * kx[None, :] + zs[:, None] * kz[None, :]))
            acc = torch.zeros(len(xs), device=self.dev, dtype=ph.dtype)
            for l, s in enumerate(Sk):
                g = self.green.g(ka[None, :], ysv[:, None], self.ys[l])
                acc = acc + (ph * g * s[None, :]).sum(1)
            out[i:i + chunk] = (acc.real + self.green.ramp(ysv, self.v_lo, self.v_hi)).cpu().numpy()
        return out

    def charges(self) -> dict:
        """Net charge per cell on each sheet (units of eps0 V mm; per unit
        length of the cell's second vector in 2D)."""
        A = self.cell.area / (self.cell.n1 * self.cell.n2)
        return {sh.name: float(self.density(u, i).sum()) * A for i, (sh, u) in enumerate(zip(self.sheets, self.u))}


# --------------------------------------------------------------------------
# a field volume and electron paths
# --------------------------------------------------------------------------


class Volume:
    """The potential and field of a :class:`SheetStack` tabulated plane by
    plane on the fine transverse grid, at heights ``ys``: periodic linear
    interpolation across, linear in ``y``.  Each plane is exact (one inverse
    FFT per component).  Heights within ``eps`` of a sheet are replaced by
    planes just above and below it: the normal field jumps across a sheet."""

    def __init__(self, stack: SheetStack, ys, dtype=torch.float32, eps: float = 1e-3):
        self.stack, self.cell = stack, stack.cell
        ys = np.asarray(ys, float)
        for yl in sorted(set(round(l.y, 9) for l in stack.layers) | set(stack.green.ifc)):
            ys = ys[np.abs(ys - yl) > eps]
            ys = np.r_[ys, yl - eps, yl + eps]
        ys = np.unique(ys)
        self.ys = torch.as_tensor(ys, device=stack.dev, dtype=stack.dt)
        V, E = [], []
        for y in ys:
            v, dx, dy, dz = stack.plane(float(y), grad=True)
            V.append(v.to(dtype))
            E.append(torch.stack((-dx, -dy, -dz), -1).to(dtype))
        self.V = torch.stack(V)
        self.E = torch.stack(E)
        self.Binv = torch.as_tensor(stack.cell.Binv, device=stack.dev, dtype=stack.dt)

    def _locate(self, xyz):
        c = self.cell
        s = xyz[:, 0] * self.Binv[0, 0] + xyz[:, 2] * self.Binv[0, 1]
        t = xyz[:, 0] * self.Binv[1, 0] + xyz[:, 2] * self.Binv[1, 1]
        fs = torch.remainder(s, 1.0) * c.n1
        ft = torch.remainder(t, 1.0) * c.n2
        i0 = torch.floor(fs).long()
        j0 = torch.floor(ft).long()
        a, b = fs - i0, ft - j0
        y = xyz[:, 1].clamp(self.ys[0], self.ys[-1])
        k0 = torch.searchsorted(self.ys, y, right=True).clamp(1, len(self.ys) - 1) - 1
        g = (y - self.ys[k0]) / (self.ys[k0 + 1] - self.ys[k0])
        return i0 % c.n1, (i0 + 1) % c.n1, j0 % c.n2, (j0 + 1) % c.n2, k0, a, b, g

    def _interp(self, T, xyz):
        i0, i1, j0, j1, k, a, b, g = self._locate(xyz)
        shape = (-1,) + (1,) * (T.dim() - 3)
        a, b, g = (v.to(T.dtype).view(shape) for v in (a, b, g))
        out = 0
        for kk, wk in ((k, 1 - g), (k + 1, g)):
            out = out + wk * ((1 - a) * ((1 - b) * T[kk, i0, j0] + b * T[kk, i0, j1])
                              + a * ((1 - b) * T[kk, i1, j0] + b * T[kk, i1, j1]))
        return out

    def potential(self, xyz):
        return self._interp(self.V, xyz)

    def field(self, xyz):
        """``E = -grad V`` [V/mm] at points ``(n, 3)``."""
        return self._interp(self.E, xyz)


@dataclass
class Paths:
    label: np.ndarray          # layer name, "fr4", "lower face", "cathode" or "stalled"
    time: np.ndarray           # us from the start
    end: np.ndarray            # (n, 3)
    paths: list | None = None  # per electron (k, 4): x, y, z, t


def trace(vol, start: np.ndarray, boards=(), open_sdf=None,
          step_max: float = 0.25, step_min: float = 0.002, max_steps: int = 20000,
          temperature: float = 87.3, store_every: int = 0, land_tol: float = 0.005,
          layers=None, y_lo: float | None = None, y_hi: float | None = None) -> Paths:
    """Follow electrons along ``-E`` from ``start`` (n, 3) until they reach a
    copper layer, enter a board's material, or leave through a face.

    The step is 0.3 of the distance to the nearest copper (or board material),
    between ``step_min`` and ``step_max``.  An electron that crosses a layer's
    height over its copper, or comes within ``land_tol`` of it there, has
    landed on it (the tabulated field is not resolved closer).  ``boards``:
    ``(y_lo, y_hi)`` of insulating boards, which an electron may cross only
    through an opening: ``open_sdf(x, z)`` is negative inside one (a hole,
    or a slot in a 2D model).  Time accumulates
    at the Walkowiak drift speed of the local field.  ``vol`` is anything
    with ``field(xyz)``; without a ``stack`` attribute, pass ``layers``,
    ``y_lo`` and ``y_hi``."""
    from .response import drift_speed
    st = getattr(vol, "stack", None)
    dev, dt = vol.dev if st is None else st.dev, torch.float64 if st is None else st.dt
    layers = st.layers if layers is None else layers
    y_lo = st.y_lo if y_lo is None else y_lo
    y_hi = st.y_hi if y_hi is None else y_hi
    pos = torch.as_tensor(np.asarray(start, float), device=dev, dtype=dt).clone()
    n = len(pos)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    label = np.full(n, "stalled", dtype=object)
    t = torch.zeros(n, device=dev, dtype=dt)
    paths = [[np.r_[p, 0.0]] for p in np.asarray(start, float)] if store_every else None
    names = [L.name for L in layers]

    def direction(p):
        e = vol.field(p).to(dt)
        mag = torch.linalg.vector_norm(e, dim=1)
        return -e / mag.clamp_min(1e-30)[:, None], mag

    for step in range(max_steps):
        idx = torch.nonzero(alive).flatten()
        if not len(idx):
            break
        p = pos[idx]
        pn = p.cpu().numpy()
        gap = np.full(len(pn), np.inf)
        for L in layers:
            dy = pn[:, 1] - L.y
            near = np.abs(dy) < step_max * 20
            if near.any():
                sd = np.maximum(L.sdf(pn[near, 0], pn[near, 2]), 0.0)
                gap[near] = np.minimum(gap[near], np.hypot(dy[near], sd))
            gap[~near] = np.minimum(gap[~near], np.abs(dy[~near]))
        if boards and open_sdf is not None:
            for b0, b1 in boards:
                inb = (pn[:, 1] > b0 - step_max) & (pn[:, 1] < b1 + step_max)
                if inb.any():
                    gap[inb] = np.minimum(gap[inb], np.abs(open_sdf(pn[inb, 0], pn[inb, 2])))
        h = (0.3 * torch.as_tensor(gap, device=dev, dtype=dt)).clamp(step_min, step_max)[:, None]
        d0, _ = direction(p)
        dm, emag = direction(p + 0.5 * h * d0)
        new = p + h * dm
        v = torch.as_tensor(drift_speed(emag.double().cpu().numpy(), "walkowiak", temperature, 0.0),
                            device=dev, dtype=dt)
        t[idx] += h[:, 0] / v.clamp_min(1e-6)
        newn = new.cpu().numpy()
        lab = np.full(len(idx), None, dtype=object)
        for li, L in enumerate(layers):
            cross = (pn[:, 1] - L.y) * (newn[:, 1] - L.y) <= 0
            if cross.any():
                den = newn[cross, 1] - pn[cross, 1]
                f = (L.y - pn[cross, 1]) / np.where(den != 0, den, 1)
                xc = pn[cross, 0] + f * (newn[cross, 0] - pn[cross, 0])
                zc = pn[cross, 2] + f * (newn[cross, 2] - pn[cross, 2])
                w = np.flatnonzero(cross)[L.sdf(xc, zc) < 0]
                lab[w] = np.where(lab[w] == None, names[li], lab[w])  # noqa: E711
            close = np.abs(newn[:, 1] - L.y) < land_tol
            if close.any():
                w = np.flatnonzero(close)[L.sdf(newn[close, 0], newn[close, 2]) < 0]
                lab[w] = np.where(lab[w] == None, names[li], lab[w])  # noqa: E711
        if boards and open_sdf is not None:
            inb = np.zeros(len(idx), bool)
            for b0, b1 in boards:
                inb |= (newn[:, 1] > b0) & (newn[:, 1] < b1)
            if inb.any():
                w = np.flatnonzero(inb)[open_sdf(newn[inb, 0], newn[inb, 2]) >= 0]
                lab[w] = np.where(lab[w] == None, "fr4", lab[w])  # noqa: E711
        lab = np.where((lab == None) & (newn[:, 1] <= y_lo), "lower face", lab)  # noqa: E711
        lab = np.where((lab == None) & (newn[:, 1] >= y_hi), "cathode", lab)  # noqa: E711
        done = lab != None  # noqa: E711
        pos[idx] = new
        if store_every and step % store_every == 0:
            tn = t[idx].cpu().numpy()
            for jj, k in enumerate(idx.cpu().numpy()):
                paths[k].append(np.r_[newn[jj], tn[jj]])
        if done.any():
            label[idx.cpu().numpy()[done]] = lab[done]
            alive[idx[torch.as_tensor(done, device=dev)]] = False
    if store_every:
        endp, tn = pos.cpu().numpy(), t.cpu().numpy()
        for k in range(n):
            paths[k].append(np.r_[endp[k], tn[k]])
        paths = [np.array(pk) for pk in paths]
    return Paths(label=np.array(label, dtype=str), time=t.cpu().numpy(), end=pos.cpu().numpy(), paths=paths)
