"""Small fitted models for the functional-export tests: crossed wire planes
(firep.wires3d), strip sheets (firep.strips) in 2D and 3D, and a spec with
several responses.  Each builder returns ``(spec, model)`` where ``model``
holds the firep objects the spec was made from."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch

from firep import config as C, crossed as X, strips as ST, wires3d as W
from firep.export import spec as S

torch.set_default_dtype(torch.float64)
PDSP = "examples/drift-2d-pdsp.yaml"
ANGLES = {"u": -35.707, "v": 35.707}


def _wire_response(planes, faces, pots, electrodes, dim, y_start, velocity=None):
    return dict(
        dim=dim, drift="drift", velocity=velocity or dict(model="walkowiak", temperature=87.3),
        faces=dict(ylo=faces[0], yhi=faces[1]), wrap=None,
        absorbers=S.wire_rows_absorber(planes), electrodes=electrodes,
        defaults=dict(y_start=y_start, tick=0.1, max_time=60.0, substeps=4, land_eps=1e-3))


def crossed_spec(images: int = 4):
    """PDSP planes with U and V crossed: drift and the U and W weighting
    potentials (``images``-wire Bloch supercells, one column per wire)."""
    cfg = C.load_with_overrides(PDSP, ())
    planes = X.planes_from_config(cfg, angles=ANGLES)
    faces = X.faces_from_config(cfg)
    dm = W.Wires3D.for_problem(planes, faces, W.Problem("drift"), device="cpu")
    dm.fit(n_per=1500, region=dict(angle=0.0, u=(-20, 20), v=(-20, 20)))
    pots = {"drift": S.wires3d_potential(dm)}
    electrodes, wms = [], {}
    for name in ("u", "w"):
        p = next(q for q in planes if q.name == name)
        wm = W.Wires3D.for_problem(planes, faces, W.Problem("weighting", name, images), device="cpu")
        wm.fit(n_per=3000, region=dict(angle=p.angle, u=(-images * p.pitch, images * p.pitch),
                                       v=(-30, 30)))
        pots[f"weight-{name}"] = S.wires3d_potential(wm)
        electrodes.append(dict(name=name, weighting=f"weight-{name}", pitch=p.pitch,
                               map=dict(kind="columns", images=images),
                               offsets=list(range(-(images // 2), images - images // 2))))
        wms[name] = wm
    spec = S.document(pots, _wire_response(planes, faces, pots, electrodes, 3, 25.0))
    return spec, SimpleNamespace(planes=planes, faces=faces, drift=dm, weighting=wms)


def slices_spec():
    """Two aligned 2D slices of the PDSP cell with U and V shifted: one spec,
    two responses, each with the W weighting potential of its own slice."""
    cfg = C.load_with_overrides(PDSP, ())
    planes = X.planes_from_config(cfg)
    faces = X.faces_from_config(cfg)
    pots, blocks, models = {}, [], []
    for i, shift in enumerate((0.0, 1.3)):
        sl = X.aligned(planes, {"u": shift, "v": -shift})
        dm = W.Wires3D.for_problem(sl, faces, W.Problem("drift"), device="cpu")
        dm.fit(n_per=600, region=dict(angle=0.0, u=(-5, 5), v=(-1, 1)))
        wm = W.Wires3D.for_problem(sl, faces, W.Problem("weighting", "w", 8), device="cpu")
        wm.fit(n_per=2000, region=dict(angle=0.0, u=(-4 * 4.71, 4 * 4.71), v=(-1, 1)))
        pots[f"drift@{i}"] = S.wires3d_potential(dm, dim=2)
        pots[f"weight-w@{i}"] = S.wires3d_potential(wm, dim=2)
        el = [dict(name="w", weighting=f"weight-w@{i}", pitch=4.71,
                   map=dict(kind="columns", images=8), offsets=list(range(-4, 4)))]
        b = _wire_response(sl, faces, pots, el, 2, 25.0)
        b.update(name=f"slice{i}", weight=0.5, drift=f"drift@{i}", meta=dict(shift=shift))
        blocks.append(b)
        models.append((dm, wm))
    spec = S.document(pots)
    spec["responses"] = blocks
    return spec, models


# --------------------------------------------------------------------------
# strips: two strip layers and a board with openings
# --------------------------------------------------------------------------

D, R_HOLE = 1.0, 0.3
A = 2 * D / math.sqrt(3)
YLO, YHI, V_CATHODE = -2.0, 30.0, -500.0
STRIP = dict(pitch=2.0, width=1.6)
LAYERS = (("w", 0.0, 200.0, 0.0), ("v", 1.5, 0.0, 1.0))      # name, y, volts, offset
BOARD = (0.0, 1.5)
TABLE = dict(model="table", e=[1.0, 10.0, 50.0, 100.0], v=[0.1, 0.8, 1.6, 2.0])


def _openings(dim):
    if dim == 2:
        return dict(kind="slots", D=D, width=math.pi * R_HOLE ** 2 / (A * D) * D)
    return dict(kind="holes", D=D, A=A, R=R_HOLE)


def _copper(dim, offset):
    from firep.export.runtime import firep_function as ff
    op = _openings(dim)
    L = dict(strips=dict(STRIP, angle=0.0, offset=offset))
    ab = ff.Layers(dict(layers=[], openings=op), [])
    return lambda x, z: ab.copper_sdf(L, np.asarray(x, float), np.asarray(z, float))


def _stack(dim, problem, n_strips=4, h=0.05, iters=400):
    Lx = 2 * STRIP["pitch"] if problem == "drift" else n_strips * STRIP["pitch"]
    Lz = 2 * A
    n1 = int(round(Lx / h))
    cell = ST.Cell((Lx, 0.0), (0.0, Lz if dim == 3 else 1.0), n1, int(round(Lz / h)) if dim == 3 else 1)
    layers = []
    for name, y, volts, off in LAYERS:
        if problem == "drift":
            vf = (lambda v: lambda x, z: np.full(np.shape(x), v))(volts)
        elif name == problem:
            vf = (lambda o: lambda x, z: (np.mod(np.round((np.asarray(x) - o) / STRIP["pitch"]),
                                                 n_strips) == 0).astype(float))(off)
        else:
            vf = lambda x, z: np.zeros(np.shape(x))  # noqa: E731
        layers.append(ST.Layer(name, y, _copper(dim, off), vf))
    green = ST.Green(YLO, YHI, (), (1.505,))
    vhi = V_CATHODE if problem == "drift" else 0.0
    st = ST.SheetStack(cell, layers, green, 0.0, vhi, (max(1, n1 // 2), 1 if dim == 2 else int(round(Lz / h)) // 2),
                       device="cpu")
    st.fit(iters=iters, tol=1e-12)
    return st


def strips_spec(dim: int = 3, n_strips: int = 4):
    """Two strip layers (W at 200 V below V at 0 V) with a board between
    them, round holes (3D) or slots (2D), the W weighting potential, and a
    tabulated speed law."""
    drift = _stack(dim, "drift")
    weight = _stack(dim, "w", n_strips)
    kmax = 0.9 * math.pi / 0.05
    pots = {"drift": S.sheets_potential(drift, kmax), "weight-w": S.sheets_potential(weight, kmax)}
    layers = [dict(name=n, y=y, strips=dict(STRIP, angle=0.0, offset=o)) for n, y, _, o in LAYERS]
    step = [STRIP["pitch"]] + ([0.0] if dim == 3 else [])
    response = dict(
        dim=dim, drift="drift", velocity=TABLE, faces=dict(ylo=YLO, yhi=YHI), wrap=None,
        absorbers=dict(kind="layers", layers=layers, openings=_openings(dim), boards=[list(BOARD)],
                       land_tol=0.005, min_step=0.002),
        electrodes=[dict(name="w", weighting="weight-w", pitch=STRIP["pitch"], period=n_strips,
                         map=dict(kind="translate", step=step), offsets=[-1, 0, 1])],
        defaults=dict(y_start=6.0, tick=0.1, max_time=40.0, substeps=4, land_eps=1e-3))
    return S.document(pots, response), SimpleNamespace(drift=drift, weight=weight)
