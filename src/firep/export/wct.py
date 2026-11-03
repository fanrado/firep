"""Wire-Cell Toolkit field response files (``.json.bz2``).

Layout, matching the Garfield-derived files WCT ships: per plane, for each wire
region n = -N..N, six paths at pitchpos (n - 1/2) p + k p/10, k = 0..5, holding
the current on the central wire.  By mirror symmetry the path at pitchpos
n p - x is firep's current on wire offset n from an electron at impact x.

The response must be tabulated on the regular half-pitch impact grid
(``response.impacts: 6``, 0 to p/2).  With ``bin_average`` it may instead be a
finer regular grid (e.g. 51 impacts, p/100 steps), and each of the six output
paths is then the trapezoid average of the current over its bin, pitchpos
+- p/20, rather than its value at one point.  Positions outside the tabulated
half pitch map back by translation and mirror symmetry: the current on wire o
from an electron at relative position r depends only on |r - o p|.

Units: WCT currents are e/ns with the sign of the electron charge, firep's are
e/us of induced charge, so wct = firep / -1000.  Time starts at launch
(tstart 0), sampled at firep's tick.  ``speed`` is informational for WCT
simulation.
"""

from __future__ import annotations

import bz2
import json

import numpy as np

FIREP_TO_WCT = -1.0e-3
PLANE_IDS = "uvw"


def current_at(current, offsets, impact, r):
    """Current (plane, t) on the central wire from an electron at relative
    position r [mm], from a table over impacts 0..p/2 and wire offsets."""
    pitch = 2.0 * impact[-1]
    s = abs(r)
    o = int(round(s / pitch))
    x = s - o * pitch                     # in [-p/2, p/2]
    if x >= 0:
        wire, xi = -o, x                  # electron at x from wire 0, wire at -o
    else:
        wire, xi = o, -x                  # mirror image
    i = int(round(xi / (impact[1] - impact[0])))
    if abs(impact[i] - xi) > 1e-6 or wire not in offsets:
        return None
    iw = int(np.flatnonzero(offsets == wire)[0])
    if i == 0 and -wire in offsets and wire != 0:
        # the x = 0 path is launched nudged off the symmetry line (firep
        # response.impact_nudge); average the mirror wires to restore symmetry
        return 0.5 * (current[:, iw, 0] + current[:, int(np.flatnonzero(offsets == -wire)[0]), 0])
    return current[:, iw, i]


def bin_average(current, offsets, impact, nout=6):
    """Resample a fine table to nout impacts, each the bin average."""
    pitch = 2.0 * impact[-1]
    h = impact[1] - impact[0]
    half = pitch / (2 * (nout - 1)) / 2    # half bin width, p/20 for nout = 6
    m = int(round(half / h))
    if abs(m * h - half) > 1e-6 or m < 1:
        raise ValueError(f"fine step {h} mm does not divide the half bin {half} mm")
    w = np.ones(2 * m + 1)
    w[0] = w[-1] = 0.5
    w /= w.sum()
    coarse = np.linspace(0.0, pitch / 2, nout)
    out = np.zeros(current.shape[:1] + (len(offsets), nout) + current.shape[-1:])
    for iw, o in enumerate(offsets):
        for k, xk in enumerate(coarse):
            acc, wsum = 0.0, 0.0
            for j, wj in zip(range(-m, m + 1), w):
                # electron at xk + j h from wire 0, seen by wire o
                c = current_at(current, offsets, impact, xk + j * h - o * pitch)
                if c is not None:
                    acc = acc + wj * c
                    wsum += wj
            out[:, iw, k] = acc / wsum
    return coarse, out


def build(arrays: dict, planes: list[str], locations: dict, origin: float, speed: float,
          nticks: int | None = None, bin_avg: bool = False) -> dict:
    """The ``FieldResponse`` object for a firep response table.

    ``arrays`` holds ``impact``, ``offsets``, ``current`` (plane, wire, impact,
    t) and ``time`` as :func:`firep.response.save_npz` writes them;
    ``locations`` maps plane name to its drift coordinate [mm], ``origin`` is
    the launch height [mm] and ``speed`` the nominal drift speed [mm/us].
    """
    impact = np.asarray(arrays["impact"], float)          # mm, 0 .. p/2
    offsets = np.asarray(arrays["offsets"], int)
    current = np.asarray(arrays["current"], float)        # (plane, wire, impact, t)
    time = np.asarray(arrays["time"], float)              # us, bin centres
    tick = float(time[1] - time[0])
    pitch = 2.0 * impact[-1]
    if not np.allclose(impact, np.linspace(0.0, pitch / 2, len(impact))):
        raise ValueError("impacts must be a regular grid from 0 to half a pitch")
    if bin_avg:
        impact, current = bin_average(current, offsets, impact)
    elif len(impact) != 6:
        raise ValueError(f"{len(impact)} impacts: use bin averaging or 6 impacts")
    nimp = len(impact)
    nt = current.shape[-1]
    nticks = nticks or nt
    if nticks < nt:
        raise ValueError(f"nticks {nticks} would truncate the {nt}-sample response")
    missing = set(planes) - set(locations)
    if missing:
        raise ValueError(f"no location for planes {missing}")
    out_planes = []
    for ip, name in enumerate(planes):
        paths = []
        for n in range(offsets.min(), offsets.max() + 1):
            iw = int(np.flatnonzero(offsets == n)[0])
            for k in range(nimp):
                i = nimp - 1 - k                          # impact x = p/2 - k p/10
                cur = np.zeros(nticks)
                c = current[ip, iw, i]
                if i == 0 and n != 0 and -n in offsets:   # nudged x = 0: symmetrise
                    c = 0.5 * (c + current[ip, int(np.flatnonzero(offsets == -n)[0]), 0])
                cur[:nt] = c * FIREP_TO_WCT
                paths.append({"PathResponse": {
                    "current": {"array": {"shape": [nticks],
                                          "elements": cur.tolist()}},
                    "pitchpos": round(n * pitch - impact[i], 6),
                    "wirepos": 0.0}})
        out_planes.append({"PlaneResponse": {
            "paths": paths,
            "planeid": PLANE_IDS.index(name) if name in PLANE_IDS else ip,
            "location": float(locations[name]),
            "pitch": pitch}})
    out_planes.sort(key=lambda p: p["PlaneResponse"]["planeid"])
    return {"FieldResponse": {
        "planes": out_planes,
        "axis": [1.0, 0.0, 0.0],
        "origin": float(origin),
        "tstart": 0.0,
        "period": tick * 1000.0,                          # ns
        "speed": float(speed) / 1000.0,                   # mm/ns
    }}


def symmetric_table(current, offsets, xs, pitch):
    """WCT's six half-pitch impacts from a table over the whole pitch.

    ``current[o, i, t]`` is the current on wire offset ``o`` from an electron
    at ``xs[i]`` from wire 0, ``xs`` covering ``-p/2 .. p/2`` in steps that
    hit every multiple of ``p/10``.  Each output impact ``x`` averages the
    electron at ``+x`` with the mirror image of the one at ``-x`` (the
    current on wire ``-o``), so a model that is only symmetric on average
    (crossed planes, phase slices) gives one symmetric table.  Returns
    ``(impact (6,), current (wire, 6, t))``."""
    offsets = np.asarray(offsets, int)
    xs = np.asarray(xs, float)
    impact = np.linspace(0.0, pitch / 2, 6)
    out = np.zeros((len(offsets), 6, current.shape[-1]))
    for k, x in enumerate(impact):
        ip, im = (int(np.argmin(np.abs(xs - s * x))) for s in (1, -1))
        if abs(xs[ip] - x) > 1e-6 * pitch or abs(xs[im] + x) > 1e-6 * pitch:
            raise ValueError(f"no electron at +-{x:.6g} mm")
        for iw, o in enumerate(offsets):
            jw = int(np.flatnonzero(offsets == -o)[0])
            out[iw, k] = 0.5 * (current[iw, ip] + current[jw, im])
    return impact, out


def plane_response(name: str, current, offsets, pitch: float, location: float,
                   nticks: int | None = None, planeid: int | None = None) -> dict:
    """One ``PlaneResponse``: ``current[wire, impact, t]`` e/us on the regular
    half-pitch grid of six impacts (0 .. p/2) for wire ``offsets``."""
    offsets = np.asarray(offsets, int)
    nimp, nt = current.shape[1], current.shape[-1]
    if nimp != 6:
        raise ValueError(f"{nimp} impacts: WCT wants 6 per half pitch")
    nticks = nticks or nt
    if nticks < nt:
        raise ValueError(f"nticks {nticks} would truncate the {nt}-sample response")
    impact = np.linspace(0.0, pitch / 2, 6)
    paths = []
    for n in range(int(offsets.min()), int(offsets.max()) + 1):
        iw = int(np.flatnonzero(offsets == n)[0])
        for k in range(nimp):
            i = nimp - 1 - k
            cur = np.zeros(nticks)
            cur[:nt] = current[iw, i] * FIREP_TO_WCT
            paths.append({"PathResponse": {
                "current": {"array": {"shape": [nticks], "elements": cur.tolist()}},
                "pitchpos": round(n * pitch - impact[i], 6),
                "wirepos": 0.0}})
    pid = planeid if planeid is not None else (PLANE_IDS.index(name) if name in PLANE_IDS else 0)
    return {"PlaneResponse": {"paths": paths, "planeid": pid, "location": float(location),
                              "pitch": float(pitch)}}


def field_response(planes: list[dict], origin: float, tick: float, speed: float) -> dict:
    """The ``FieldResponse`` holding ``planes`` (from :func:`plane_response`);
    ``tick`` in us and ``speed`` in mm/us, as firep has them."""
    planes = sorted(planes, key=lambda p: p["PlaneResponse"]["planeid"])
    return {"FieldResponse": {"planes": planes, "axis": [1.0, 0.0, 0.0], "origin": float(origin),
                              "tstart": 0.0, "period": tick * 1000.0, "speed": float(speed) / 1000.0}}


def write(path: str, fr: dict) -> None:
    opener = bz2.open if str(path).endswith(".bz2") else open
    with opener(path, "wt") as fp:
        json.dump(fr, fp)


def read(path: str) -> dict:
    opener = bz2.open if str(path).endswith(".bz2") else open
    with opener(path, "rt") as fp:
        return json.load(fp)
