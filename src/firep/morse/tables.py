"""Field-response tables and drift-path sampling schemes.

A :class:`ResponseTable` is one sensing plane's fine response: the current on
the electrode at offset ``o`` (at ``o * pitch``) from one electron launched on
the response plane at impact ``x`` across the pitch of electrode 0,

    current[o, j, t]   e/us, positive for a collected electron,
    x_j = j * pitch / N,   j = -N/2 .. N/2   (both cell edges included),

and, for a 3D model, the same resolved along the electrode at ``nz``
positions over one crossing period, ``along[o, j, l, t]``.  The two cell edges
are one physical path seen from two cells, ``current[o, N/2] ==
current[o + 1, -N/2]``, so a position anywhere in the plane, ``X = c * pitch
+ x_j``, has the current ``current[w - c, j]`` on electrode ``w``.

A :class:`PathScheme` says how a simulation uses such a table:

``density``
    paths per pitch, at multiples of ``pitch / density`` (must divide ``N``);
    Wire-Cell's files have 10 (six per half pitch, mirrored).
``make``
    ``point`` takes the fine path at each position; ``average`` takes the
    trapezoid average of the fine paths within half a spacing of it.
``apply``
    how a charge at position ``X`` is shared between the paths: ``nearest``,
    ``linear`` between the two bracketing paths (Wire-Cell's DepoTransform,
    ``weightstrat`` 2), or ``half``, an even split between the two bracketing
    paths regardless of where in between (``weightstrat`` 1).
``symmetrize``
    replace each path by the average of it and the mirror image of its
    partner, ``(R[o, x] + R[-o, -x]) / 2``, as Wire-Cell's files are made.
``along``
    ``average`` uses the along-electrode average; ``resolved`` uses the
    position along the electrode (3D tables only; exact for charge in the
    cell of electrode 0).

The same scheme, applied to a table, also gives the signal processing's
response: :meth:`SampledResponse.region_average` is Wire-Cell's
``Response::wire_region_average``, each path weighted by the length of the
pitch interval nearest to it within the wire region.
"""

from __future__ import annotations

import bz2
import json
import math
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path

import numpy as np

PLANE_INDEX = {"u": 0, "v": 1, "w": 2}


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------


@dataclass
class ResponseTable:
    plane: str
    pitch: float  # mm
    offsets: np.ndarray  # (no,) int, contiguous
    current: np.ndarray  # (no, N + 1, nt) e/us
    tick: float  # us
    along: np.ndarray | None = None  # (no, N + 1, nz, nt)
    along_length: float | None = None  # mm, crossing period
    label: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.offsets = np.asarray(self.offsets, int)
        if not np.all(np.diff(self.offsets) == 1):
            raise ValueError("offsets must be contiguous")
        n = self.current.shape[1] - 1
        if n < 1 or n % 2:
            raise ValueError("a table needs an odd number of impacts over the full pitch")

    # -- geometry --------------------------------------------------------
    @property
    def N(self) -> int:
        """Fine steps per pitch."""
        return self.current.shape[1] - 1

    @property
    def xs(self) -> np.ndarray:
        return (np.arange(self.N + 1) - self.N // 2) * self.pitch / self.N

    @property
    def nt(self) -> int:
        return self.current.shape[-1]

    @property
    def time(self) -> np.ndarray:
        return np.arange(self.nt) * self.tick

    @property
    def omax(self) -> int:
        return int(np.abs(self.offsets).max())

    @property
    def nz(self) -> int:
        return 0 if self.along is None else self.along.shape[2]

    def row(self, o: int) -> int:
        return int(o - self.offsets[0])

    def has(self, o: int) -> bool:
        return self.offsets[0] <= o <= self.offsets[-1]

    def charge(self) -> np.ndarray:
        """Net induced charge (no, N+1) per path."""
        return self.current.sum(axis=-1) * self.tick

    def describe(self) -> str:
        s = (f"{self.label or 'table'} plane {self.plane}: pitch {self.pitch} mm, "
             f"{self.N} steps/pitch, offsets {self.offsets[0]}..{self.offsets[-1]}, "
             f"{self.nt} x {self.tick} us")
        if self.along is not None:
            s += f", along {self.nz} x {self.along_length:.3f} mm"
        return s


def load_results_table(path: str | Path, plane: str, label: str | None = None) -> ResponseTable:
    """A table written by ``results/scripts`` (``runs/results/<det>/<variant>.npz``)."""
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    info = next(p for p in meta["planes"] if p["name"] == plane)
    along = z[f"{plane}_along"].astype(float) if f"{plane}_along" in z.files else None
    alen = None
    if along is not None:
        alen = float(meta.get("along_length", {}).get(plane, 0.0)) or None
    return ResponseTable(
        plane=plane, pitch=float(info["pitch"]), offsets=np.array(info["offsets"]),
        current=z[f"{plane}_current"].astype(float), tick=float(meta["tick"]),
        along=along, along_length=alen,
        label=label or f"{meta.get('detector', '?')}/{meta.get('variant', '?')}",
        meta=dict(source=str(path), detector=meta.get("detector"),
                  variant=meta.get("variant"), speed=meta.get("speed"),
                  y0=meta.get("y0"), title=meta.get("title")))


def load_wct_table(path: str | Path, plane: str, label: str | None = None) -> ResponseTable:
    """A Wire-Cell ``FieldResponse`` file.  Its paths (current on the central
    wire from an electron at ``pitchpos``, mirror symmetric) become a table at
    the file's own impact spacing (pitch/10 for the usual six per half pitch).
    Units go from e/ns, electron negative, to e/us, collected positive."""
    d = json.load(bz2.open(path) if str(path).endswith(".bz2") else open(path))
    fr = d["FieldResponse"] if "FieldResponse" in d else d
    pl = fr["planes"][PLANE_INDEX[plane]]
    pl = pl.get("PlaneResponse", pl)
    pitch = float(pl["pitch"])
    paths = {}
    for p in pl["paths"]:
        p = p.get("PathResponse", p)
        cur = p["current"]
        cur = cur.get("array", cur)
        cur = np.asarray(cur.get("elements", cur), float) * -1.0e3
        paths[int(round(float(p["pitchpos"]) / pitch * 100))] = cur
    keys = sorted(k for k in paths if k >= 0)
    step = min(np.diff(sorted(set(abs(k) for k in paths)))) if len(paths) > 1 else 10
    N = int(round(100 / step))
    nt = len(next(iter(paths.values())))
    regions = max(abs(k) for k in keys) // 100
    offsets = np.arange(-regions, regions + 1)

    def lookup(r100):
        for q in (r100, -r100):
            if q in paths:
                return paths[q]
        return None

    cur = np.zeros((len(offsets), N + 1, nt))
    for io, o in enumerate(offsets):
        for jj in range(N + 1):
            j = jj - N // 2
            # the path of region n at impact x >= 0 has pitchpos n p - x; for
            # x < 0 use the mirror (region -n at -x).  At x = +-p/2 two regions
            # share a |pitchpos| with different currents (3D models), so take
            # the region's own key first.
            r = (int(o) * 100 - j * step) * (1 if j >= 0 else -1)
            v = paths.get(r)
            if v is None:
                v = lookup(r)
            if v is not None:
                cur[io, jj] = v
    tick = float(fr["period"]) * 1e-3
    return ResponseTable(plane=plane, pitch=pitch, offsets=offsets, current=cur, tick=tick,
                         label=label or Path(path).name.split(".")[0],
                         meta=dict(source=str(path), speed=float(fr.get("speed", 0)) * 1e3,
                                   origin=fr.get("origin")))


def load_table(spec: str, plane: str, label: str | None = None) -> ResponseTable:
    """``path.npz`` (results table) or ``path.json[.bz2]`` (Wire-Cell)."""
    if spec.endswith(".npz"):
        return load_results_table(spec, plane, label)
    return load_wct_table(spec, plane, label)


def results_table_path(repo: str | Path, detector: str, variant: str) -> Path:
    return Path(repo) / "runs" / "results" / detector / f"{variant}.npz"


# --------------------------------------------------------------------------
# sampling schemes
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PathScheme:
    density: int = 10
    make: str = "point"  # point | average
    apply: str = "linear"  # nearest | linear | half
    symmetrize: bool = False
    along: str = "average"  # average | resolved

    def __post_init__(self):
        if self.make not in ("point", "average"):
            raise ValueError(f"make: {self.make!r}")
        if self.apply not in ("nearest", "linear", "half"):
            raise ValueError(f"apply: {self.apply!r}")
        if self.along not in ("average", "resolved"):
            raise ValueError(f"along: {self.along!r}")

    @property
    def name(self) -> str:
        s = f"d{self.density}-{self.make}-{self.apply}"
        if self.symmetrize:
            s += "-sym"
        if self.along == "resolved":
            s += "-along"
        return s

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def parse(cls, spec) -> "PathScheme":
        """A dict, a PathScheme, a preset name, or ``key=value,...``."""
        if isinstance(spec, PathScheme):
            return spec
        if isinstance(spec, dict):
            return cls(**spec)
        if spec in SCHEME_PRESETS:
            return SCHEME_PRESETS[spec]
        kw = {}
        for part in str(spec).split(","):
            k, v = part.split("=")
            k = k.strip()
            if k == "density":
                kw[k] = int(v)
            elif k == "symmetrize":
                kw[k] = v.strip().lower() in ("1", "true", "yes")
            else:
                kw[k] = v.strip()
        return cls(**kw)

    def sample(self, table: ResponseTable) -> "SampledResponse":
        return SampledResponse.build(table, self)


SCHEME_PRESETS = {
    # what Wire-Cell simulates with one of firep's (or Garfield's) files
    "wct": PathScheme(density=10, make="point", apply="linear", symmetrize=True),
    "wct-half": PathScheme(density=10, make="point", apply="half", symmetrize=True),
    # the table as computed
    "fine": PathScheme(density=20, make="point", apply="linear"),
    "fine-nearest": PathScheme(density=20, make="point", apply="nearest"),
    "fine-along": PathScheme(density=20, make="point", apply="linear", along="resolved"),
}


@dataclass
class SampledResponse:
    """The paths a scheme keeps: one every ``h = pitch/density`` across a
    cell at ``x_m = m h``, both cell edges included when the density is even
    (as in Wire-Cell's files, the ``+p/2`` path is the table's own, not the
    next cell's ``-p/2`` path: in a 3D model an edge electron's landing
    depends on where along the electrode it starts, and the along-averaged
    table keeps both).  ``R[o, k]`` is the current on electrode offset ``o``
    from the path's own cell.  Charge is shared between the paths of the
    cell it is in."""

    table: ResponseTable
    scheme: PathScheme
    xm: np.ndarray  # (nm,) mm, ascending
    R: np.ndarray  # (no, nm, nt) or (no, nm, nz, nt) when along-resolved
    step: int  # fine steps per path spacing

    @classmethod
    def build(cls, table: ResponseTable, scheme: PathScheme) -> "SampledResponse":
        N = table.N
        if N % scheme.density:
            raise ValueError(f"density {scheme.density} does not divide the table's {N} steps per pitch")
        if scheme.along == "resolved" and table.along is None:
            raise ValueError("along=resolved needs a 3D table with an along axis")
        s = N // scheme.density
        mmax = int(math.floor((N // 2) / s))
        ms = np.arange(-mmax, mmax + 1)
        src = table.along if scheme.along == "resolved" else table.current
        no = len(table.offsets)
        R = np.zeros((no, len(ms)) + src.shape[2:])
        for k, m in enumerate(ms):
            g = int(m * s)
            if scheme.make == "point":
                R[:, k] = _fine_rel(table, src, g)
            else:  # trapezoid average over [g - s/2, g + s/2] in fine steps
                half = s / 2.0
                lo, hi = int(math.ceil(g - half)), int(math.floor(g + half))
                gs = np.arange(lo, hi + 1)
                w = np.ones(len(gs))
                if abs(lo - (g - half)) < 1e-9:
                    w[0] = 0.5
                if abs(hi - (g + half)) < 1e-9:
                    w[-1] = 0.5
                w /= w.sum()
                for gi, wi in zip(gs, w):
                    R[:, k] += wi * _fine_rel(table, src, int(gi))
        out = cls(table=table, scheme=scheme, xm=ms * s * table.pitch / N, R=R, step=s)
        if scheme.symmetrize:
            out._symmetrize()
        return out

    # -- structure -------------------------------------------------------
    @property
    def density(self) -> int:
        return self.scheme.density

    @property
    def h(self) -> float:
        return self.table.pitch / self.density

    @property
    def offsets(self) -> np.ndarray:
        return self.table.offsets

    @property
    def nm(self) -> int:
        return len(self.xm)

    @property
    def has_edges(self) -> bool:
        return bool(np.isclose(self.xm[0], -0.5 * self.table.pitch))

    def _symmetrize(self):
        """R[o, x] <- (R[o, x] + R[-o, -x]) / 2, as Wire-Cell's files are made."""
        no = len(self.offsets)
        R = self.R.copy()
        o0 = int(self.offsets[0])
        nm = self.nm
        for k in range(nm):
            km = nm - 1 - k  # xm is symmetric about 0
            for io in range(no):
                jo = -int(self.offsets[io]) - o0
                if 0 <= jo < no:
                    R[io, k] = 0.5 * (self.R[io, k] + self.R[jo, km])
        self.R = R

    # -- charge sharing --------------------------------------------------
    def _extended(self):
        p = self.table.pitch
        if self.has_edges:
            return self.xm, [(0, k) for k in range(self.nm)]
        xe = np.concatenate([[self.xm[-1] - p], self.xm, [self.xm[0] + p]])
        mp = [(-1, self.nm - 1)] + [(0, k) for k in range(self.nm)] + [(1, 0)]
        return xe, mp

    def weights(self, X: np.ndarray):
        """For charges at ``X`` (mm): ``(cell, k, w)``, each (n, 2)."""
        X = np.atleast_1d(np.asarray(X, float))
        p = self.table.pitch
        c = np.floor((X + 0.5 * p) / p + 1e-12).astype(int)
        x = X - c * p
        xe, mp = self._extended()
        i0 = np.clip(np.searchsorted(xe, x + 1e-12, side="right") - 1, 0, len(xe) - 2)
        f = np.clip((x - xe[i0]) / (xe[i0 + 1] - xe[i0]), 0.0, 1.0)
        dc = np.array([m[0] for m in mp])
        kk = np.array([m[1] for m in mp])
        cells = np.stack([c + dc[i0], c + dc[i0 + 1]], 1)
        ks = np.stack([kk[i0], kk[i0 + 1]], 1)
        if self.scheme.apply == "nearest":
            near = f > 0.5
            w = np.stack([~near, near], 1).astype(float)
        elif self.scheme.apply == "linear":
            w = np.stack([1 - f, f], 1)
        else:
            w = np.full(f.shape + (2,), 0.5)
        return cells, ks, w

    def currents(self, k: int, l: int | None = None) -> np.ndarray:
        """(no, nt) currents of path ``k``, at along bin ``l`` if resolved."""
        R = self.R[:, k]
        if R.ndim == 3:
            R = R[:, l] if l is not None else R.mean(axis=1)
        return R

    # -- signal processing response ---------------------------------------
    def region_weights(self) -> np.ndarray:
        """Wire-Cell ``wire_region_average`` weights: the length of the
        pitch interval closest to each path, within the cell, over the
        pitch (half for the two edge paths)."""
        p = self.table.pitch
        mids = 0.5 * (self.xm[1:] + self.xm[:-1])
        lo = np.concatenate([[-0.5 * p], mids])
        hi = np.concatenate([mids, [0.5 * p]])
        return np.maximum(hi - lo, 0.0) / p

    def region_average(self) -> np.ndarray:
        """Average response (no, nt) on each electrode offset from charge
        spread over the cell: SP's per-wire-region response."""
        R = self.R if self.R.ndim == 3 else self.R.mean(axis=2)
        return np.einsum("k,okt->ot", self.region_weights(), R)


def _fine_rel(table: ResponseTable, src: np.ndarray, g: int) -> np.ndarray:
    """Currents (no, ...) on offsets relative to cell 0 from fine position
    ``g``: the table's own path for ``|g| <= N/2``, otherwise translated
    (position g in cell c is g - cN in cell 0, offsets shifted by c)."""
    N = table.N
    c = 0 if abs(g) <= N // 2 else int(math.floor((g + N // 2) / N))
    j = g - c * N
    out = np.zeros((len(table.offsets),) + src.shape[2:])
    cur = src[:, j + N // 2]
    # current on electrode (relative to cell 0) o comes from offset o - c
    for io, o in enumerate(table.offsets):
        oo = int(o) - c
        if table.has(oo):
            out[io] = cur[table.row(oo)]
    return out


def exact_region_average(table: ResponseTable) -> np.ndarray:
    """Trapezoid average over all fine paths of the cell (no, nt); both
    edge paths are in the table (``j = +-N/2``)."""
    w = np.ones(table.N + 1)
    w[0] = w[-1] = 0.5
    w /= w.sum()
    return np.einsum("j,ojt->ot", w, table.current)


def decimated(table: ResponseTable, factor: int) -> ResponseTable:
    """Every ``factor``-th fine path (a coarser table)."""
    if table.N % factor:
        raise ValueError("factor must divide N")
    sl = slice(None, None, factor)
    return replace(table, current=table.current[:, sl].copy(),
                   along=None if table.along is None else table.along[:, sl].copy())
