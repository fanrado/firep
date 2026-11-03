"""Response tensors for *tred* (``reference/tred``, docs/response.org).

tred convolves a drifted charge grid with a response current tensor: N-1
transverse dimensions sampled at ``npp`` paths per electrode pitch, and one
causal time dimension that starts with the charge at the response plane.  A
transverse index splits as ``k * npp + j``:

* ``k`` is the sensing electrode's offset from the electron's own cell,
  ``o = k - (Np - 1)/2`` for ``Np`` (odd) electrodes;
* ``j`` is the electron's position in its cell, the bin centre
  ``delta_j = (j - (npp - 1)/2) * p / npp`` from the cell's electrode.

So ``R[k*npp + j, t]`` is the current on electrode ``o`` from an electron at
``delta_j``.  This is the layout :func:`tred.response.ndlarsim` produces from
an NDLar quadrant (and tred's interlaced convolution consumes), extended to 2D
for wires, where tred has no loader of its own.  An even ``npp`` puts no path
over an electrode's centre; an odd one puts one there.  Either way no path
sits on a cell boundary.

Two files are written:

* ``.npz`` -- the full tensor per plane (2D: one per wire plane, ``(Np*npp, nt)``;
  3D: ``(Np*npp, Np*npp, nt)``), with ``spacing`` (transverse mm then tick
  ns, in tred's Wire-Cell units), ``start`` (the response plane, mm),
  ``axis`` (-1, time last), and the metadata as JSON;
* ``.npy`` (3D only) -- the NDLar quadrant, ``raw[i, j, t]`` the current on
  the pixel of interest from an electron at ``((i + 1/2) h, (j + 1/2) h)``,
  ``h = p / npp``, which ``tred.response.ndlarsim(path, (n, n), npp)`` loads.

Currents are e/us of induced charge, positive for a collected electron, as in
the NDLar files: summed over ticks and times the tick in us, a collecting
response gives 1.
"""

from __future__ import annotations

import json

import numpy as np


def impacts(pitch: float, npp: int) -> np.ndarray:
    """The non-negative in-cell positions tred needs, ``delta_j >= 0`` [mm]."""
    h = pitch / npp
    j = np.arange(npp)
    d = (j - 0.5 * (npp - 1)) * h
    return d[d >= -1e-12]


def _index(values: np.ndarray, x: float, what: str) -> int:
    i = int(np.argmin(np.abs(values - x)))
    if abs(values[i] - x) > 1e-6:
        raise ValueError(f"no {what} at {x:.6g} mm (have {values})")
    return i


# --------------------------------------------------------------------------
# 2D: wires
# --------------------------------------------------------------------------


def wire_tensor(current: np.ndarray, offsets: np.ndarray, impact: np.ndarray,
                pitch: float, npp: int, nticks: int | None = None) -> np.ndarray:
    """One plane's tred tensor ``(Np*npp, nt)`` from a firep table
    ``current[wire offset, impact, t]`` on the impacts of :func:`impacts`.

    Negative positions use the mirror image: the current on wire ``o`` from an
    electron at ``-delta`` is that on wire ``-o`` from ``+delta``.  A path
    at ``delta = 0`` (odd ``npp``) is launched nudged off the symmetry line
    (``response.impact_nudge``), so the mirror pair is averaged there.
    """
    offsets = np.asarray(offsets, int)
    half = int(offsets.max())
    if offsets.min() != -half:
        raise ValueError("wire offsets must be symmetric")
    nw = 2 * half + 1
    nt = current.shape[-1]
    nticks = nticks or nt
    if nticks < nt:
        raise ValueError(f"nticks {nticks} would truncate the {nt}-sample response")
    h = pitch / npp
    out = np.zeros((nw * npp, nticks))
    row = {int(o): int(np.flatnonzero(offsets == o)[0]) for o in offsets}
    for k in range(nw):
        o = k - half
        for j in range(npp):
            d = (j - 0.5 * (npp - 1)) * h
            ii = _index(impact, abs(d), "impact")
            if abs(d) < 1e-12:
                c = 0.5 * (current[row[o], ii] + current[row[-o], ii])
            elif d > 0:
                c = current[row[o], ii]
            else:
                c = current[row[-o], ii]
            out[k * npp + j, :nt] = c
    return out


def wire_tensors(arrays: dict, planes: list[str], npp: int, nticks: int | None = None) -> dict:
    """``{plane: tensor}`` from a firep response table (``firep response`` npz)."""
    impact = np.asarray(arrays["impact"], float)
    pitch = arrays.get("pitch")
    if pitch is None:
        raise ValueError("pitch is needed (the metadata's pitch_mm)")
    want = impacts(float(pitch), npp)
    for d in want:
        _index(impact, d, "impact")
    return {p: wire_tensor(np.asarray(arrays["current"][ip], float), arrays["offsets"],
                           impact, float(pitch), npp, nticks)
            for ip, p in enumerate(planes)}


def table_tensor(current: np.ndarray, offsets, xs, pitch: float, npp: int,
                 nticks: int | None = None) -> np.ndarray:
    """A tred tensor from a table over the whole pitch: ``current[o, i, ...]``
    on wire (or strip) offset ``o`` from an electron at ``xs[i]`` from
    electrode 0, ``xs`` including every bin centre ``delta_j``.  Any trailing
    axes (along the wire, then time) are kept: ``(Np*npp, ..., nt)``.  Needs
    no mirror symmetry."""
    offsets = np.asarray(offsets, int)
    xs = np.asarray(xs, float)
    half = int(offsets.max())
    if offsets.min() != -half:
        raise ValueError("offsets must be symmetric")
    h = pitch / npp
    nw = 2 * half + 1
    nt = current.shape[-1]
    nticks = nticks or nt
    if nticks < nt:
        raise ValueError(f"nticks {nticks} would truncate the {nt}-sample response")
    out = np.zeros((nw * npp,) + current.shape[2:-1] + (nticks,))
    for k in range(nw):
        iw = int(np.flatnonzero(offsets == k - half)[0])
        for j in range(npp):
            d = (j - 0.5 * (npp - 1)) * h
            out[k * npp + j, ..., :nt] = current[iw, _index(xs, d, "impact")]
    return out


# --------------------------------------------------------------------------
# 3D: pixels
# --------------------------------------------------------------------------


def ndlar_to_tred(raw: np.ndarray, npp: int) -> np.ndarray:
    """The tred tensor from an NDLar quadrant, as ``tred.response.ndlarsim``
    builds it: mirror the quadrant into the full square, then reverse the
    order of the pixel blocks so that block ``k`` is pixel offset
    ``k - (Np - 1)/2`` from the electron's cell."""
    if npp % 2:
        raise ValueError("the NDLar quadrant needs an even number of paths per pitch")
    h0, h1, nt = raw.shape
    full = np.zeros((2 * h0, 2 * h1, nt), raw.dtype)
    full[h0:, h1:] = raw
    full[:h0, h1:] = raw[::-1]
    full[h0:, :h1] = raw[:, ::-1]
    full[:h0, :h1] = raw[::-1, ::-1]
    nx, nz = 2 * h0 // npp, 2 * h1 // npp
    full = full.reshape(nx, npp, nz, npp, nt)[::-1, :, ::-1]
    return np.ascontiguousarray(full.reshape(nx * npp, nz * npp, nt))


def pixel_quadrant(drift, weight, npp: int = 10, tick: float = 0.05,
                   y_start: float | None = None, t_max: float | None = None,
                   temperature: float = 87.0, substeps: int = 8,
                   device: str | None = None):
    """The NDLar quadrant for a pixel drift cell and its N x N weighting solve
    (:class:`firep.pixel.SheetPotential`), and the arrival times.

    Paths are traced once per in-cell position (the drift cell is periodic)
    and each is read against the weighting potential at every pixel offset the
    quadrant needs.  Returns ``(raw, info)``; ``raw`` is (n, n, nt) e/us with
    ``n = npp * N / 2``.
    """
    import torch

    from .. import pixel as X

    if npp % 2:
        raise ValueError("the NDLar quadrant needs an even number of paths per pitch")
    arr, warr = drift.arr, weight.arr
    p = arr.pitch
    if warr.ncell % 2 == 0:
        raise ValueError("the weighting domain needs an odd number of pixels")
    N = warr.ncell
    h = p / npp
    n = npp * N // 2
    y0 = float(y_start if y_start is not None else arr.top - 1e-3)
    dev = drift.device
    dt = drift.dtype
    # in-cell starts: the npp x npp bin centres
    d = (np.arange(npp) - 0.5 * (npp - 1)) * h
    dx, dz = np.meshgrid(d, d, indexing="ij")
    starts = torch.tensor(np.column_stack((dx.ravel(), np.full(dx.size, y0), dz.ravel())),
                          device=dev, dtype=dt)
    if t_max is None:
        # half again the uniform-field drift time, plus margin for the slow
        # paths near the pad edges
        e = drift.evaluate(starts[:1], grad=True)[1][0, 1].abs()
        v = float(X.bnl_speed(e, temperature))
        t_max = 1.5 * (y0 - arr.y_floor) / v + 20.0
    paths = X.trace(drift, starts, tick, t_max, substeps=substeps, temperature=temperature)
    nt = len(paths.t)
    arrived = torch.isfinite(paths.arrived) & torch.isfinite(paths.pad[:, 0])
    raw = np.zeros((n, n, nt - 1))
    xs = (np.arange(n) + 0.5) * h
    cell = np.floor(xs / p + 0.5).astype(int)                 # the electron's cell
    jin = np.rint((xs - cell * p) / h + 0.5 * (npp - 1)).astype(int)  # its bin in the cell
    for i in range(n):
        idx = torch.as_tensor(jin[i] * npp + jin, device=dev)
        # translate each in-cell path to its cell (cell[i], cell[k])
        xyz = paths.xyz[idx].clone()
        shift = torch.as_tensor(cell * p, device=dev, dtype=dt)
        xyz[..., 0] += cell[i] * p
        xyz[..., 2] += shift[:, None]
        # after arrival Q is exactly 1 on the pixel of interest and 0 elsewhere
        px = paths.pad[idx, 0] + cell[i] * p
        pz = paths.pad[idx, 1] + shift
        on = arrived[idx] & (px.abs() < 0.5 * p) & (pz.abs() < 0.5 * p)
        Q = X.induced_charge(weight, xyz, paths.arrived[idx], paths.t, on)
        raw[i] = (torch.diff(Q, dim=1) / tick).cpu().numpy()
    info = dict(npp=npp, pitch=p, ncell=N, tick_us=tick, y_start=y0, t_max=t_max,
                arrival_us=paths.arrived.cpu().numpy().reshape(npp, npp).tolist())
    return raw, info


# --------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------


def save_npz(path: str, tensors: dict, spacing: list[float], start: float, meta: dict) -> None:
    """``tensors`` maps names (planes, or "pixel") to tred tensors; ``spacing``
    is in tred's units (mm, ns)."""
    meta = dict(meta, layout="tred: index k*npp + j = electrode offset k-(Np-1)/2, "
                "in-cell bin j; time last, causal from the response plane",
                units=dict(current="e/us", spacing="mm, ns", start="mm"))
    np.savez_compressed(path, spacing=np.asarray(spacing, float), start=float(start), axis=-1,
                        metadata=np.array(json.dumps(meta, indent=1)),
                        **{k: v.astype(np.float32) for k, v in tensors.items()})


def load_npz(path: str):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["metadata"]))
    tensors = {k: z[k] for k in z.files if k not in ("spacing", "start", "axis", "metadata")}
    return tensors, dict(spacing=z["spacing"], start=float(z["start"]), axis=int(z["axis"])), meta
