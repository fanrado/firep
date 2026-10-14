"""ProtoDUNE vertical drift (PDVD) charge-readout plane: geometry and the
four models of the strip note.

Coordinates: ``y`` is the drift axis (toward the cathode), ``x`` across the
collection (W) strips and ``z`` along them.  A strip plane at angle ``a``
(degrees from +z) has the pitch coordinate ``xi = x cos a - z sin a``.

The anode (from the PDVD strip and field-response files, and the nominal
biases):

    layer   y [mm]  potential [V]   copper
    shield   16.4      -1500        solid plane, perforated   (top of board 1)
    U        13.2       -500        strips, 7.65 pitch, +60 deg (bottom of board 1)
    V         3.2          0        strips, 7.65 pitch, -60 deg (top of board 2)
    W         0.0      +1000        strips, 5.1 pitch,   0 deg  (bottom of board 2)

Boards: FR4, 3.2 mm, between U and the shield and between W and V.  Holes of
2.5 mm diameter go through both boards on one triangular lattice: rows along
z spaced ``D = 2.55`` mm in x, holes ``A = 2 D / sqrt 3`` apart along a row,
alternate rows staggered by ``A / 2``.  Every inter-strip gap (0.5 mm) lies
on a row of holes: W strips are centred on the even rows, and the U and V
gaps fall on every third row of their own directions (the triangular lattice
has rows along 0 and +-60 degrees).

Faces: a grounded plane 10 mm below W and the cathode at 250 mm, at the
potential that gives 500 V/cm above the shield.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

D = 2.55                          # hole-row spacing [mm]
A = 2 * D / math.sqrt(3)          # hole spacing along a row [mm]
R_HOLE = 1.25                     # hole radius [mm]
GAP = 0.5                         # inter-strip gap [mm]
Y_LO, Y_HI = -10.0, 250.0          # grounded face, cathode [mm]
E_DRIFT = 50.0                    # V/mm (500 V/cm)
BOARDS = ((0.0, 3.2), (13.2, 16.4))
EPS_FR4, EPS_LAR = 4.4, 1.505


@dataclass(frozen=True)
class Plane:
    name: str
    y: float
    potential: float
    pitch: float | None = None       # None: a solid (perforated) plane
    angle: float = 0.0               # degrees from +z
    offset: float = 0.0              # strip-centre position in xi [mm]

    @property
    def width(self):
        return None if self.pitch is None else self.pitch - GAP


PLANES = (
    Plane("shield", 16.4, -1500.0),
    Plane("u", 13.2, -500.0, 3 * D, 60.0, 1.5 * D),
    Plane("v", 3.2, 0.0, 3 * D, -60.0, 1.5 * D),
    Plane("w", 0.0, 1000.0, 2 * D, 0.0, 0.0),
)
V_CATHODE = PLANES[0].potential - E_DRIFT * (Y_HI - PLANES[0].y)
OPEN = math.pi * R_HOLE ** 2 / (A * D)      # open-area fraction of a perforated layer


def plane(name):
    return next(p for p in PLANES if p.name == name)


# --------------------------------------------------------------------------
# signed distances (negative in the copper)
# --------------------------------------------------------------------------


def hole_distance(x, z):
    """Distance to the nearest hole centre (triangular lattice)."""
    k0 = np.round(np.asarray(x) / D)
    best = np.full(np.shape(x), np.inf)
    for dk in (-1, 0, 1):
        k = k0 + dk
        par = np.mod(k, 2)
        j = np.round(z / A - 0.5 * par)
        zc = (j + 0.5 * par) * A
        best = np.minimum(best, np.hypot(x - k * D, z - zc))
    return best


def strip_sdf(xi, pitch, width, offset):
    """Signed distance to a periodic row of strips in their pitch coordinate."""
    delta = np.mod(xi - offset + 0.5 * pitch, pitch) - 0.5 * pitch
    return np.abs(delta) - 0.5 * width


def xi_of(p: Plane, x, z, angle=None):
    a = math.radians(p.angle if angle is None else angle)
    return x * math.cos(a) - z * math.sin(a)


def sdf_full(p: Plane):
    """The real 3D layer: strips (or a solid plane) with round holes."""
    def f(x, z):
        holes = R_HOLE - hole_distance(x, z)
        if p.pitch is None:
            return holes
        return np.maximum(strip_sdf(xi_of(p, x, z), p.pitch, p.width, p.offset), holes)
    return f


def sdf_slots(p: Plane, open_fraction: float = OPEN):
    """2D aligned model: every plane parallel to W (angle 0), each hole row a
    slot along z whose width keeps the open-area fraction of the holes."""
    s = open_fraction * D

    def f(x, z):
        row = np.abs(x - D * np.round(x / D))
        slots = 0.5 * s - row
        if p.pitch is None:
            return slots
        return np.maximum(strip_sdf(x, p.pitch, p.width, p.offset), slots)
    return f


def chords(z0: float):
    """Half-widths of the hole openings, by row parity, in the cut z = z0."""
    out = []
    for par in (0, 1):
        j = np.round(z0 / A - 0.5 * par)
        dz = abs(z0 - (j + 0.5 * par) * A)
        out.append(math.sqrt(R_HOLE ** 2 - dz ** 2) if dz < R_HOLE else 0.0)
    return out


def sdf_slice(p: Plane, z0: float):
    """2D phase slice at height z0 along W: the cut of the real holes there,
    with U and V at their own pitch (angle 0) shifted to where their strips
    sit relative to the point (0, z0)."""
    c = chords(z0)
    off = p.offset + (z0 * math.sin(math.radians(p.angle)) if p.pitch is not None else 0.0)

    def f(x, z):
        k = np.round(x / D)
        par = np.mod(k, 2).astype(int)
        half = np.where(par == 0, c[0], c[1])
        holes = np.where(half > 0, half - np.abs(x - k * D), -np.inf)
        # neighbouring rows' openings can be nearer than the nearest row's
        for dk in (-1, 1):
            kk = k + dk
            hh = np.where(np.mod(kk, 2).astype(int) == 0, c[0], c[1])
            holes = np.maximum(holes, np.where(hh > 0, hh - np.abs(x - kk * D), -np.inf))
        if p.pitch is None:
            return holes
        return np.maximum(strip_sdf(x, p.pitch, p.width, off), holes)
    return f


# --------------------------------------------------------------------------
# cells and problems
# --------------------------------------------------------------------------


def frame_angle(problem: str) -> float:
    """The rotation (degrees about y) of the frame in which a problem's cell
    is a rectangle: the sensing strips run along its second axis.  The
    triangular hole lattice is unchanged by these rotations."""
    return plane(problem).angle if problem in ("u", "v") else 0.0


def rotate(theta: float, v):
    """A vector of the rotated frame in physical ``(x, z)``."""
    c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    return (c * v[0] + s * v[1], -s * v[0] + c * v[1])


def cell_size(model: str, problem: str, n_strips: int | None = None):
    """``(Lx, Lz)`` of the rectangular cell in the problem's frame.  Drift: 6
    rows across (15.3 mm) and, in 3D, 3 holes along (8.83 mm).  Weighting:
    ``n_strips`` of the sensing plane across; along, 3 holes for W and 6 for
    U and V (the structure's period along a 60-degree row)."""
    two_d = model in ("slots", "slice")
    if problem == "drift":
        return 6 * D, (1.0 if two_d else 3 * A)
    p = plane(problem)
    Lx = n_strips * p.pitch
    base = 6 * D if (two_d or problem == "w") else 12 * D
    if abs(Lx / base - round(Lx / base)) > 1e-9:
        raise ValueError(f"{n_strips} {problem} strips are not a whole number of base cells")
    if two_d:
        return Lx, 1.0
    return Lx, (3 * A if problem == "w" else 6 * A)


def cell_vectors(model: str, problem: str, n_strips: int | None = None):
    """``(e1, e2)`` in physical ``(x, z)``: the rectangle of :func:`cell_size`
    rotated into the problem's frame (2D models are never rotated: there
    every plane is parallel to W)."""
    Lx, Lz = cell_size(model, problem, n_strips)
    if model in ("slots", "slice"):
        return (Lx, 0.0), (0.0, Lz)
    th = frame_angle(problem)
    return rotate(th, (Lx, 0.0)), rotate(th, (0.0, Lz))


def voltage_fn(p: Plane, problem: str, n_strips: int | None, model: str, z0: float = 0.0):
    """The potential of each copper point of layer ``p``."""
    if problem == "drift":
        return lambda x, z: np.full(np.shape(x), p.potential)
    if p.name != problem:
        return lambda x, z: np.zeros(np.shape(x))
    two_d = model in ("slots", "slice")
    off = p.offset
    if model == "slice":
        off = p.offset + z0 * math.sin(math.radians(p.angle))

    def f(x, z):
        xi = x if two_d else xi_of(p, x, z)
        j = np.round((xi - off) / p.pitch)
        return (np.mod(j, n_strips) == 0).astype(float)
    return f


def layer_sdf(p: Plane, model: str, z0: float = 0.0):
    if model in ("full", "nofr4", "fr4"):
        return sdf_full(p)
    if model == "slots":
        return sdf_slots(p)
    if model == "slice":
        return sdf_slice(p, z0)
    raise ValueError(model)


def faces(problem: str):
    """``(y_lo, y_hi, v_lo, v_hi)``."""
    if problem == "drift":
        return Y_LO, Y_HI, 0.0, V_CATHODE
    return Y_LO, Y_HI, 0.0, 0.0


def hole_nearest(x, z):
    """``(distance, cx, cz)`` of the nearest hole centre."""
    k0 = np.round(np.asarray(x, float) / D)
    best = np.full(np.shape(x), np.inf)
    bx = np.zeros(np.shape(x))
    bz = np.zeros(np.shape(x))
    for dk in (-1, 0, 1):
        k = k0 + dk
        par = np.mod(k, 2)
        j = np.round(z / A - 0.5 * par)
        cx, cz = k * D, (j + 0.5 * par) * A
        d = np.hypot(x - cx, z - cz)
        better = d < best
        best = np.where(better, d, best)
        bx = np.where(better, cx, bx)
        bz = np.where(better, cz, bz)
    return best, bx, bz


# models: "slots" and "slice" (2D, uniform), "nofr4" (3D, uniform), "fr4" (3D, FR4 boards)
MODELS = ("slots", "slice", "nofr4", "fr4")
N_WEIGHT = {"w": 21, "u": 24, "v": 24}


def build(model: str, problem: str, h: float, H: float, n_strips: int | None = None,
          z0: float = 0.0, device="cuda:0", n_wall: int = 8, table_dtype=None):
    """The :class:`firep.strips.SheetStack` of one model and problem.

    ``h``: fine-grid spacing, ``H``: coarse spacing of the density factor
    (mm).  ``n_strips``: weighting cell size (default ``N_WEIGHT``).
    ``z0``: the height along W of a phase slice."""
    import torch
    from firep import strips as S
    if problem != "drift" and n_strips is None:
        n_strips = N_WEIGHT[problem]
    e1, e2 = cell_vectors(model, problem, n_strips)
    L1, L2 = math.hypot(*e1), math.hypot(*e2)
    two_d = model in ("slots", "slice")
    cell = S.Cell(e1, e2, int(round(L1 / h)), 1 if two_d else int(round(L2 / h)))
    layers = [S.Layer(p.name, p.y, layer_sdf(p, model, z0), voltage_fn(p, problem, n_strips, model, z0))
              for p in PLANES]
    ylo, yhi, vlo, vhi = faces(problem)
    if model == "fr4":
        ifc = sorted({b for bd in BOARDS for b in bd})
        eps = []
        for lo, hi in zip([ylo] + ifc, ifc + [yhi]):
            mid = 0.5 * (lo + hi)
            eps.append(EPS_FR4 if any(b0 < mid < b1 for b0, b1 in BOARDS) else EPS_LAR)
        green = S.Green(ylo, yhi, ifc, eps)
        extra = S.hole_sheets(cell, BOARDS, hole_nearest, R_HOLE, EPS_FR4, EPS_LAR, n_wall=n_wall,
                              device=device, dtype=torch.float64)
    else:
        green = S.Green(ylo, yhi, (), (EPS_LAR,))
        extra = []
    coarse = (max(1, int(round(L1 / H))), 1 if two_d else max(1, int(round(L2 / H))))
    return S.SheetStack(cell, layers, green, vlo, vhi, coarse, extra=extra, device=device,
                        table_dtype=table_dtype)


def open_sdf(model: str, z0: float = 0.0):
    """Signed distance to the board openings (negative inside one): round
    holes in 3D, slots in the 2D aligned model, the cut holes in a slice."""
    if model in ("nofr4", "fr4"):
        return lambda x, z: hole_distance(x, z) - R_HOLE
    if model == "slots":
        s = OPEN * D
        return lambda x, z: np.abs(x - D * np.round(x / D)) - 0.5 * s
    c = chords(z0)

    def f(x, z):
        best = np.full(np.shape(x), np.inf)
        k0 = np.round(np.asarray(x) / D)
        for dk in (-1, 0, 1):
            k = k0 + dk
            half = np.where(np.mod(k, 2).astype(int) == 0, c[0], c[1])
            d = np.where(half > 0, np.abs(x - k * D) - half, np.inf)
            best = np.minimum(best, d)
        return best
    return f
