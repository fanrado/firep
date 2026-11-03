"""Language-neutral specs of firep solutions, for the functional runtimes.

A spec is a JSON document::

    {"format": "firep-function", "version": 1,
     "potentials": {NAME: {"dim": 2|3, "terms": [TERM, ...]}, ...},
     "response": {...} | null,
     "provenance": {...}}

Each TERM is one of six types, each implemented identically by the Python,
C++ and JavaScript runtimes in ``firep/export/runtime``:

``linear_y``
    a ramp between two faces;
``wire_rows``
    the analytic basis of :class:`firep.siren.HarmonicBaseline`, with the fitted
    coefficients folded in: per conductor a monopole and two dipole
    coefficients, plus the hyperbolic wall terms that zero it on the faces;
``siren``
    the network of :class:`firep.siren.FieldModel`, weights included;
``slab_cosine``
    a :class:`firep.pixel.SheetPotential`: per source sheet a table of cosine
    coefficients and the slab Green's function;
``wire_rows_3d``
    the crossed wire planes of :class:`firep.wires3d.Wires3D`: per plane the
    row basis and its Bloch modes, with the fitted coefficients;
``sheets``
    a :class:`firep.strips.SheetStack`: per source sheet the Fourier
    coefficients of its density over the cell's reciprocal lattice.

A weighting potential is divided by its sensing wire's potential here, so every
weighting spec is dimensionless.

The ``response`` block makes the spec a functional field response: which
potential drifts, which weights each electrode, the velocity model, the
absorbing conductors and the faces.  See the runtime's docstring for how the
three parts (fields, flow, Ramo in charge form) fit together.
"""

from __future__ import annotations

import datetime
import json
import math

import numpy as np
import torch

from .. import __version__

FORMAT = "firep-function"
VERSION = 1


def _f(a) -> list:
    return np.asarray(a.detach().cpu().numpy() if torch.is_tensor(a) else a, float).tolist()


# --------------------------------------------------------------------------
# 2D: FieldModel
# --------------------------------------------------------------------------


def field_model_terms(model, scale: float = 1.0, tol: float = 0.0) -> list[dict]:
    """Terms of a :class:`firep.siren.FieldModel`, times ``scale``.

    The baseline's de-trending (``a_lo``, ``a_hi``) is linear in ``y`` and is
    folded into the ``linear_y`` term; its wall correction is folded through
    the coefficients into four vectors over the wall harmonics.  The network is
    dropped when its read-out is identically zero (an analytic-only model);
    with ``tol`` > 0 it is also dropped when ``|scale * head|_1`` is below
    ``tol`` (an upper bound on its contribution, in the potential's units).
    """
    b = model.baseline
    terms = []
    if b.mode != "none":
        v0, v1 = b.v_ground, b.v_cathode
        if b.mode == "wires":
            coeff = b.coeff.detach().double().cpu()
            v0 -= float(b.a_lo.double().cpu() @ coeff)
            v1 -= float(b.a_hi.double().cpu() @ coeff)
        terms.append(dict(type="linear_y", y0=b.ylo, y1=b.yhi, v0=v0 * scale, v1=v1 * scale))
    if b.mode == "wires":
        n = b.cx.numel()
        c = coeff.numpy() * scale
        mono = c[:n]
        dx = c[n:2 * n] if b.multipole >= 1 else np.zeros(n)
        dy = c[2 * n:3 * n] if b.multipole >= 1 else np.zeros(n)
        t = dict(type="wire_rows", k=b.k,
                 rows=dict(x=_f(b.cx), y=_f(b.cy), r=_f(b.cr),
                           c=mono.tolist(), dx=dx.tolist(), dy=dy.tolist()))
        if b.n_wall:
            cs = coeff * scale
            # the basis subtracts the wall correction: fold the sign in here
            w = [-(getattr(b, f"wall_m{i}").double().cpu() @ cs) for i in (1, 2, 3, 4)]
            t["wall"] = dict(ylo=b.ylo, yhi=b.yhi, q=_f(b.wall_q),
                             **{f"w{i + 1}": _f(w[i]) for i in range(4)})
        terms.append(t)

    net, enc = model.net, model.encoding
    head_w = net.head.weight.detach().double().cpu()[0]
    head_b = float(net.head.bias.detach().double().cpu()[0])
    out_scale = float(model.output_scale) * scale
    bound = abs(out_scale) * float(head_w.abs().sum())
    if bound == 0.0 or bound < tol:
        if out_scale * head_b != 0.0:
            # A constant: fold it into the ramp.
            if not terms:
                terms.append(dict(type="linear_y", y0=b.ylo, y1=b.yhi, v0=0.0, v1=0.0))
            terms[0]["v0"] += out_scale * head_b
            terms[0]["v1"] += out_scale * head_b
        return terms
    layers = [dict(omega=float(L.omega), W=_f(L.linear.weight.double()),
                   b=_f(L.linear.bias.double())) for L in net.body]
    terms.append(dict(type="siren", period=enc.period, harmonics=int(enc.modes.numel()),
                      y_center=enc.y_center, y_scale=enc.y_scale, layers=layers,
                      head=dict(w=_f(head_w), b=head_b), scale=out_scale))
    return terms


def field_model_potential(model, scale: float = 1.0, tol: float = 0.0) -> dict:
    return dict(dim=2, terms=field_model_terms(model, scale, tol))


def combined_spec(cm, y_start: float | str = "auto", tick: float = 0.1,
                  max_time: float = 200.0, substeps: int = 4, n_wires: int | None = None,
                  tol: float = 0.0) -> dict:
    """The functional field response of a :class:`firep.response.CombinedModel`."""
    geom = cm.geom
    pots = {"drift": field_model_potential(cm.model, 1.0, tol)}
    electrodes = []
    for e in cm.cfg.electrodes_by_y:
        w = cm.weighting.get(e.name)
        if w is None:
            continue
        pots[f"weight-{e.name}"] = field_model_potential(w.model, 1.0 / w.unit, tol)
        count = n_wires or w.cfg.electrode(w.plane).lattice.count
        half = (count - 1) // 2
        electrodes.append(dict(name=e.name, weighting=f"weight-{e.name}", pitch=w.pitch,
                               offsets=list(range(-half, half + 1))))
    if y_start == "auto":
        top = max(e.plane for e in cm.cfg.electrodes)
        y_start = geom.yhi - 0.01 * (geom.yhi - top)
    velocity = dict(model=cm.velocity, temperature=cm.temperature)
    if cm.velocity == "constant":
        velocity["mobility"] = cm.mobility
    response = dict(
        dim=2, drift="drift", velocity=velocity,
        faces=dict(ylo=geom.ylo, yhi=geom.yhi),
        wrap=dict(xlo=geom.xlo, width=geom.width),
        absorbers=dict(kind="wires", period=geom.width, x=_f(geom.cx), y=_f(geom.cy),
                       r=_f(geom.cr), electrode=[c.electrode for c in geom.conductors]),
        electrodes=electrodes,
        defaults=dict(y_start=float(y_start), tick=tick, max_time=max_time,
                      substeps=substeps, land_eps=1e-3),
    )
    return document(pots, response, source=dict(drift=cm.cfg.name))


# --------------------------------------------------------------------------
# 3D: SheetPotential (pixels)
# --------------------------------------------------------------------------


def sheet_potential(sp, scale: float = 1.0, tol: float = 0.0) -> dict:
    """A :class:`firep.pixel.SheetPotential` as a ``slab_cosine`` term.

    With ``tol`` > 0, trailing modes whose coefficients are all below
    ``tol * max|A|`` are cut (the table stays square)."""
    arr = sp.arr
    A = sp.A.detach().double().cpu().numpy() * scale
    M = A.shape[-1] - 1
    if tol > 0:
        big = np.abs(A).max(0) >= tol * np.abs(A).max()
        keep = np.flatnonzero(big.any(0) | big.any(1))
        M = int(keep.max()) if len(keep) else 0
        A = A[:, :M + 1, :M + 1]
    green = dict(kind=sp.kind, top=float(arr.top),
                 pcb=None if arr.pcb is None else float(arr.pcb), y0=float(arr.y_floor))
    term = dict(type="slab_cosine", k=sp.k, M=M, planes=[float(p) for p in sp.planes],
                A=[a.ravel().tolist() for a in A], green=green, offset=sp.offset * scale,
                h_y=1e-4)
    return dict(dim=3, terms=[term])


def pixel_spec(drift, weight, temperature: float = 87.0, y_start: float | None = None,
               tick: float = 0.05, max_time: float = 200.0, substeps: int = 8,
               tol: float = 0.0) -> dict:
    """The functional field response of a pixel drift cell and its N x N
    weighting solve (both :class:`firep.pixel.SheetPotential`)."""
    arr, warr = drift.arr, weight.arr
    if arr.shape.kind not in ("rounded_square", "disk", "annulus"):
        raise ValueError(f"pad kind {arr.shape.kind!r} has no functional absorber yet")
    if not math.isclose(arr.pitch, warr.pitch):
        raise ValueError("drift and weighting pitches differ")
    y_top = max(arr.y_pad) if isinstance(arr.y_pad, (tuple, list)) else float(arr.y_pad)
    half = (warr.ncell - 1) // 2
    offsets = [[i, j] for i in range(-half, half + 1) for j in range(-half, half + 1)]
    pots = {"drift": sheet_potential(drift, 1.0, tol), "weight-pad": sheet_potential(weight, 1.0, tol)}
    s = arr.shape
    response = dict(
        dim=3, drift="drift", velocity=dict(model="bnl", temperature=temperature),
        faces=dict(ylo=arr.y_floor, yhi=arr.top),
        wrap=dict(width=arr.width),
        absorbers=dict(kind="pads", pitch=arr.pitch,
                       shape=dict(kind=s.kind, half=s.half, radius=s.radius),
                       y_top=y_top, y_floor=arr.y_floor),
        electrodes=[dict(name="pad", weighting="weight-pad", pitch=arr.pitch, offsets=offsets)],
        defaults=dict(y_start=float(y_start if y_start is not None else arr.top - 1e-3),
                      tick=tick, max_time=max_time, substeps=substeps, land_eps=1e-3),
    )
    return document(pots, response, source=dict(kind="pixel"))


# --------------------------------------------------------------------------
# crossed wire planes (firep.wires3d) and strip sheets (firep.strips)
# --------------------------------------------------------------------------


def wires3d_potential(model, dim: int = 3, cols=None) -> dict:
    """A fitted :class:`firep.wires3d.Wires3D` as a ``wire_rows_3d`` term (plus
    the ramp, for a drift solve).

    The column normalisation is folded into the coefficients.  A weighting
    solve keeps its right-hand sides (``cols``: which, default all) as the
    columns of one potential.  ``dim = 2`` evaluates it at ``z = 0`` (every
    plane at angle zero: the aligned and phase-slice models)."""
    if dim == 2 and any(abs(p.angle) > 1e-12 for p in model.planes):
        raise ValueError("a 2D spec needs every plane at angle zero")
    coeff = (model.coeff / model.scale[:, None]).double().cpu().numpy()
    if cols is not None:
        coeff = coeff[:, list(cols)]
    nrhs = coeff.shape[1]
    planes, s = [], 0
    for i, p in enumerate(model.planes):
        n = model.ncols_plane[i]
        hb = model.rows[i]
        wall = None
        if hb.n_wall:
            wall = dict(q=_f(hb.wall_q), **{f"m{j}": _f(getattr(hb, f"wall_m{j}").double())
                                            for j in (1, 2, 3, 4)})
        planes.append(dict(name=p.name, angle=float(p.angle), pitch=float(p.pitch),
                           offset=float(p.offset), y=float(p.y), r=float(p.radius),
                           detrend=dict(lo=_f(hb.a_lo.double()), hi=_f(hb.a_hi.double())),
                           wall=wall, modes=_f(model.modes[i].double()).copy() if len(model.modes[i]) else [],
                           coeff=coeff[s:s + n].tolist()))
        s += n
    terms = []
    if model.problem.kind == "drift":
        terms.append(dict(type="linear_y", y0=model.ylo, y1=model.yhi,
                          v0=model.v_ground, v1=model.v_cathode))
    terms.append(dict(type="wire_rows_3d", ylo=model.ylo, yhi=model.yhi, nterms=model.nterms,
                      nterms_near=model.nterms_near, near_dy=model.near_dy, nrhs=nrhs,
                      planes=planes))
    return dict(dim=dim, nrhs=nrhs, terms=terms)


def wire_rows_absorber(planes) -> dict:
    """The ``rows`` absorber of a list of :class:`firep.crossed.PlaneSpec`."""
    return dict(kind="rows", planes=[dict(name=p.name, angle=float(p.angle), pitch=float(p.pitch),
                                          offset=float(p.offset), y=float(p.y), r=float(p.radius))
                                     for p in planes])


def sheets_potential(stack, kmax: float, dim: int | None = None) -> dict:
    """A fitted :class:`firep.strips.SheetStack` (uniform medium) as a ``sheets``
    term plus its ramp.

    Modes with ``|k| > kmax`` are dropped (``kmax`` below the grid's Nyquist
    wavenumber), and of each ``+-k`` pair one is kept with its coefficient
    doubled: the densities are real.  The medium's permittivity is folded into
    the coefficients."""
    g = stack.green
    if not g.uniform:
        raise ValueError("only a uniform medium has a functional form here")
    dim = dim or (2 if stack.cell.n2 == 1 else 3)
    S = stack.spectra()
    N = stack.cell.n1 * stack.cell.n2
    kx = stack.kx.double().cpu().numpy().ravel()
    kz = stack.kz.double().cpu().numpy().ravel()
    ka = np.hypot(kx, kz)
    nyq = min(math.pi / (math.hypot(*stack.cell.e1) / stack.cell.n1),
              math.pi / (math.hypot(*stack.cell.e2) / stack.cell.n2) if stack.cell.n2 > 1 else math.inf)
    if kmax >= nyq:
        raise ValueError(f"kmax {kmax} reaches the grid's Nyquist wavenumber {nyq:.4g}")
    tiny = 1e-9 * max(1.0, kmax)
    half = (kx > tiny) | ((np.abs(kx) <= tiny) & (kz > tiny))
    zero = ka <= tiny
    keep = (ka <= kmax) & (half | zero)
    order = np.argsort(ka[keep], kind="stable")
    sel = np.flatnonzero(keep)[order]
    fac = np.where(zero[sel], 1.0, 2.0) / N
    # the medium: the uniform Green's function is the unit slab's over eps
    probe = torch.tensor([0.3, 2.0], dtype=torch.float64, device=stack.dev)
    from ..strips import slab_green
    ys0 = float(stack.ys[0])
    yv = torch.full_like(probe, ys0 + 1.0)
    ratio = (g.g(probe, yv, ys0) / slab_green(probe, yv, ys0, g.ylo, g.yhi)).cpu().numpy()
    if not np.allclose(ratio, ratio[0], rtol=1e-12):
        raise ValueError("the medium's Green's function is not a scaled unit slab")
    fac = fac * float(ratio[0])
    sheets = []
    for l, Sl in enumerate(S):
        c = Sl.detach().cpu().numpy().ravel()[sel] * fac
        sheets.append(dict(y=float(stack.ys[l]), re=c.real.tolist(), im=c.imag.tolist()))
    term = dict(type="sheets", ylo=g.ylo, yhi=g.yhi, kx=kx[sel].tolist(),
                kz=None if dim == 2 else kz[sel].tolist(), sheets=sheets, cut=36.0)
    terms = []
    if stack.v_lo != 0.0 or stack.v_hi != 0.0:
        terms.append(dict(type="linear_y", y0=g.ylo, y1=g.yhi, v0=float(stack.v_lo), v1=float(stack.v_hi)))
    terms.append(term)
    return dict(dim=dim, terms=terms)


# --------------------------------------------------------------------------
# the document
# --------------------------------------------------------------------------


def document(potentials: dict, response: dict | None = None, source: dict | None = None) -> dict:
    return dict(format=FORMAT, version=VERSION, potentials=potentials, response=response,
                provenance=dict(producer=f"firep {__version__}", created=datetime.datetime.now(
                    datetime.timezone.utc).isoformat(timespec="seconds"), **(source or {})))


def dumps(spec: dict, indent: int | None = None) -> str:
    """JSON with every float written to round-trip exactly."""
    return json.dumps(spec, indent=indent, allow_nan=False)
