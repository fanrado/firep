"""YAML configuration for pixel-readout field solves.

A pixel run is described by the chip geometry, where the pixel plane sits, the
drift length, the drift field and the liquid-argon temperature::

    version: 1
    name: larpix-v2a
    drift:
      distance: 150.7     # mm, pixel-plane bottom (board surface) to cathode
      field: 500.0        # V/cm
      temperature: 87.0   # K, for the electron mobility when tracing paths
    pixel_plane:
      position: 9.9       # mm, height (y) of the pixel plane (the board surface)
      thickness: 0.1      # mm; the pixels span [position, position + thickness]
    chip:
      pitch: 4.4          # mm
      pixel_size: 3.5     # mm, side of the square pixel
      chamfer_radius: 0.7 # mm, corner radius of the pixel outline
    paths:
      launches_per_side: 10   # per pixel cell: 10 x 10 on a 0.44 mm grid
      start_below_cathode: 0.1  # mm
      tick: 0.05          # us
      n_ticks: 4000
      substeps: 4         # RK4 steps per tick

Every key is optional: values are merged onto :func:`default_dict` (the
LArPix-v2a geometry above).  Unknown keys are an error.

Conventions (firep's): ``y`` is the drift axis, the pixel plane is at the
bottom and the cathode at the top.  The pixel plane is grounded.  The cathode
sits at ``y = position + distance`` (the total length of the detector) and
its potential is that of two parallel plates a drift distance apart,
``V = -field * distance`` (500 V/cm over 150.7 mm gives -7535 V, as in
pochoir's run-pixel-field.sh).

The board between the pixels is a charged-up insulator: zero normal field on
its surface (``PadArray(pcb=0)``), in both the drift and the weighting solve.
A pixel of non-zero thickness is two charge sheets, on its bottom and top
faces; a thickness of 0 gives one sheet.

The ``numerics`` block holds the solver resolution.  ``auto`` scales it with
the geometry so that the drift cell keeps a 2.5 um fine grid and 20 modes per
mm, and the weighting domain 10 um and 10 modes per mm, as in the LArPix-v2a
comparison with pochoir.  Check the fit residuals each solve reports after
changing the geometry.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import yaml

from .config import ConfigError, _build, deep_merge, set_path

# edge-band scales (mm) of the pad basis, and its polynomial part
EDGE_SCALES = [0.02, 0.05, 0.1, 0.2, 0.4, 1.0]


def _poly(d):
    return [(p, q) for p in range(d + 1) for q in range(d + 1 - p)]


def drift_basis(_ring=0):
    """Basis of the drift-cell pad: degree-6 polynomials, plain and in each edge band."""
    return _poly(6) + [(p, q, s) for s in EDGE_SCALES for (p, q) in _poly(6)]


def weight_basis(ring):
    """Basis of the weighting pads, by ring around the sensing pad (0 is the centre)."""
    d = {0: 6, 1: 6, 2: 4}.get(ring, 2)
    sc = EDGE_SCALES if ring <= 1 else [0.05, 0.2, 1.0]
    return _poly(d) + [(p, q, s) for s in sc for (p, q) in _poly(d)]


# --------------------------------------------------------------------------
# schema
# --------------------------------------------------------------------------


def _positive(path, **vals):
    for k, v in vals.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not v > 0:
            raise ConfigError(f"{path}.{k} must be a positive number, got {v!r}")


@dataclass
class Drift:
    distance: float = 150.7  # mm, pixel-plane bottom to cathode
    field: float = 500.0  # V/cm
    temperature: float = 87.0  # K

    def __post_init__(self):
        _positive("drift", distance=self.distance, field=self.field, temperature=self.temperature)


@dataclass
class PixelPlane:
    position: float = 9.9  # mm, the pixel plane: board surface and pixel bottom face
    thickness: float = 0.1  # mm, the pixels stand this far above it

    def __post_init__(self):
        if not isinstance(self.thickness, (int, float)) or self.thickness < 0:
            raise ConfigError(f"pixel_plane.thickness must be >= 0, got {self.thickness!r}")
        if not isinstance(self.position, (int, float)) or self.position < 0:
            raise ConfigError(f"pixel_plane.position must be >= 0, got {self.position!r}")


@dataclass
class Chip:
    pitch: float = 4.4  # mm
    pixel_size: float = 3.5  # mm, side of the square pixel
    chamfer_radius: float = 0.7  # mm, corner radius

    def __post_init__(self):
        _positive("chip", pitch=self.pitch, pixel_size=self.pixel_size)
        if self.pixel_size >= self.pitch:
            raise ConfigError(f"chip.pixel_size ({self.pixel_size}) must be smaller than "
                              f"chip.pitch ({self.pitch})")
        if not 0 <= self.chamfer_radius <= self.pixel_size / 2:
            raise ConfigError(f"chip.chamfer_radius must lie in [0, pixel_size/2], "
                              f"got {self.chamfer_radius}")


@dataclass
class PathsCfg:
    launches_per_side: int = 10  # launches per pixel cell, per side
    start_below_cathode: float = 0.1  # mm
    tick: float = 0.05  # us
    n_ticks: int = 4000
    substeps: int = 4  # RK4 steps per tick

    def __post_init__(self):
        for k in ("launches_per_side", "n_ticks", "substeps"):
            v = getattr(self, k)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ConfigError(f"paths.{k} must be a positive integer, got {v!r}")
        _positive("paths", tick=self.tick)
        if not isinstance(self.start_below_cathode, (int, float)) or self.start_below_cathode < 0:
            raise ConfigError("paths.start_below_cathode must be >= 0")


@dataclass
class Resolution:
    grid: Any = "auto"  # fine-grid nodes across the domain
    modes: Any = "auto"  # highest transverse mode number M
    nodes: Any = "auto"  # fit nodes on the pads (before the 75/25 split)


@dataclass
class Numerics:
    weighting_pads: int = 5  # pads per side of the weighting domain (odd)
    drift: Resolution = field(default_factory=Resolution)
    weighting: Resolution = field(default_factory=Resolution)
    seed: int = 1

    def __post_init__(self):
        if not isinstance(self.weighting_pads, int) or self.weighting_pads < 3 \
                or self.weighting_pads % 2 == 0:
            raise ConfigError("numerics.weighting_pads must be an odd integer >= 3")
        for name in ("drift", "weighting"):
            r = getattr(self, name)
            for k in ("grid", "modes", "nodes"):
                v = getattr(r, k)
                if v != "auto" and not (isinstance(v, int) and v > 0):
                    raise ConfigError(f"numerics.{name}.{k} must be 'auto' or a positive integer")


@dataclass
class PixelConfig:
    version: int = 1
    name: str = "larpix-v2a"
    drift: Drift = field(default_factory=Drift)
    pixel_plane: PixelPlane = field(default_factory=PixelPlane)
    chip: Chip = field(default_factory=Chip)
    paths: PathsCfg = field(default_factory=PathsCfg)
    numerics: Numerics = field(default_factory=Numerics)

    def __post_init__(self):
        if self.drift.distance - self.paths.start_below_cathode <= self.pixel_plane.thickness:
            raise ConfigError("paths.start_below_cathode puts the launches below the pixel top")

    # ---- derived geometry --------------------------------------------------
    @property
    def y_bottom(self) -> float:
        """The pixel plane: the board surface and the pixels' bottom face."""
        return self.pixel_plane.position

    @property
    def y_top(self) -> float:
        """The pixel top face."""
        return self.pixel_plane.position + self.pixel_plane.thickness

    @property
    def y_cathode(self) -> float:
        return self.y_bottom + self.drift.distance

    @property
    def cathode_voltage(self) -> float:
        """Parallel plates: ``-E d`` with the pixel plane grounded (V/cm -> V/mm)."""
        return -self.drift.field / 10.0 * self.drift.distance

    @property
    def temperature(self) -> float:
        return self.drift.temperature

    @property
    def y_start(self) -> float:
        """Launch height of the paths."""
        return self.y_cathode - self.paths.start_below_cathode

    def launch_spacing(self) -> float:
        return self.chip.pitch / self.paths.launches_per_side

    def cell_launches(self) -> np.ndarray:
        """``(n*n, 2)`` launch points ``(x, z)`` over one pixel cell, on a grid
        offset by half a step from the cell corner, folded into the cell centred
        on the pixel (as pochoir's starts)."""
        s, p = self.launch_spacing(), self.chip.pitch
        u = (np.arange(self.paths.launches_per_side) + 0.5) * s
        u = (u + p / 2) % p - p / 2
        X, Z = np.meshgrid(u, u, indexing="ij")
        return np.column_stack((X.ravel(), Z.ravel()))

    def quadrant_launches(self) -> np.ndarray:
        """Launch points ``(x, z)`` over one quadrant of the weighting domain,
        relative to the sensing pixel's centre, on the same grid."""
        s = self.launch_spacing()
        half = self.numerics.weighting_pads * self.chip.pitch / 2
        u = (np.arange(int(np.floor(half / s + 1e-9))) + 0.5) * s
        X, Z = np.meshgrid(u, u, indexing="ij")
        return np.column_stack((X.ravel(), Z.ravel()))

    def pad_shape(self):
        from .pixel import PadShape
        return PadShape("rounded_square", self.chip.pixel_size / 2, self.chip.chamfer_radius)

    def pad_array(self, ncell: int):
        from .pixel import PadArray
        y_pad = (self.y_bottom, self.y_top) if self.pixel_plane.thickness > 0 else self.y_top
        return PadArray(pitch=self.chip.pitch, ncell=ncell, shape=self.pad_shape(), y_pad=y_pad,
                        top=self.y_cathode, pcb=0.0)

    def resolution(self, which: str) -> tuple[int, int, int]:
        """``(grid, modes, nodes)`` of the "drift" or "weighting" solve, ``auto`` resolved."""
        if which == "drift":
            n, step, per_mm, nodes = 1, 0.0025, 20.0, 20000
        elif which == "weighting":
            n = self.numerics.weighting_pads
            step, per_mm, nodes = 0.01, 10.0, 40000 if n == 5 else 60000
        else:
            raise ValueError(f"unknown solve {which!r}")
        width = n * self.chip.pitch
        r = getattr(self.numerics, which)
        grid = r.grid if r.grid != "auto" else int(round(width / step)) | 1
        modes = r.modes if r.modes != "auto" else int(round(per_mm * width))
        count = r.nodes if r.nodes != "auto" else nodes
        return int(grid), int(modes), int(count)

    def describe(self) -> str:
        c, p = self.chip, self.pixel_plane
        lines = [
            f"{self.name}: pixels {c.pixel_size} mm (corner radius {c.chamfer_radius} mm) "
            f"at {c.pitch} mm pitch",
            f"  pixel plane: y = {self.y_bottom:g} to {self.y_top:g} mm (thickness {p.thickness:g} mm), "
            f"grounded; board between pixels: charged-up, zero normal field",
            f"  cathode: y = {self.y_cathode:g} mm at {self.cathode_voltage:g} V "
            f"({self.drift.field:g} V/cm over {self.drift.distance:g} mm)",
            f"  temperature: {self.temperature:g} K",
            f"  paths: {self.paths.launches_per_side}^2 per cell from y = {self.y_start:g} mm, "
            f"{len(self.quadrant_launches())} over a quadrant of the "
            f"{self.numerics.weighting_pads} x {self.numerics.weighting_pads} domain; "
            f"tick {self.paths.tick:g} us x {self.paths.n_ticks}",
        ]
        for w in ("drift", "weighting"):
            g, m, n = self.resolution(w)
            lines.append(f"  {w}: grid {g}, modes {m}, fit nodes {n}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


def default_dict() -> dict:
    return to_dict(PixelConfig())


def from_dict(data: dict | None) -> PixelConfig:
    merged = deep_merge(default_dict(), data or {})
    if merged.get("version") != 1:
        raise ConfigError(f"pixel config version {merged.get('version')!r} not supported (use 1)")
    return _build(PixelConfig, merged)


def load(path: str | None, sets: tuple[str, ...] = ()) -> PixelConfig:
    """Load a YAML file (or the defaults, with ``path=None``), then apply
    ``KEY=VALUE`` overrides such as ``chip.pitch=4.0``."""
    data: dict = {}
    if path:
        with open(path) as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ConfigError(f"{path}: expected a mapping at the top level")
    data = deep_merge(default_dict(), data)
    for item in sets:
        if "=" not in item:
            raise ConfigError(f"--set {item!r}: expected KEY=VALUE")
        key, val = item.split("=", 1)
        set_path(data, key, yaml.safe_load(val))
    return from_dict(data)


def to_dict(cfg: PixelConfig) -> dict:
    return copy.deepcopy(asdict(cfg))


def to_yaml(cfg: PixelConfig) -> str:
    return yaml.safe_dump(to_dict(cfg), sort_keys=False)


# --------------------------------------------------------------------------
# solving
# --------------------------------------------------------------------------


def step_key(cfg: PixelConfig, step: str) -> dict:
    """The part of the configuration a step's output depends on, used to
    decide whether a saved output can be reused."""
    d = to_dict(cfg)
    fields_ = dict(drift={k: d["drift"][k] for k in ("distance", "field")},
                   pixel_plane=d["pixel_plane"], chip=d["chip"], numerics=d["numerics"])
    if step in ("drift", "weighting"):
        return fields_
    if step == "paths":
        return dict(fields_, temperature=d["drift"]["temperature"], paths=d["paths"])
    raise ValueError(f"unknown step {step!r}")


def solve(cfg: PixelConfig, which: str, device: str = "cpu", log=print):
    """Solve the drift cell (``which="drift"``) or the weighting domain
    (``"weighting"``).  Returns ``(SheetPotential, info)``; ``info`` carries
    the held-out fit residuals and the configuration."""
    import torch

    from . import pixel as X

    ncell = 1 if which == "drift" else cfg.numerics.weighting_pads
    grid, modes, count = cfg.resolution(which)
    arr = cfg.pad_array(ncell)
    ii, jj, own, _ = X.pad_nodes(arr, grid, count, np.random.default_rng(cfg.numerics.seed))
    t0 = time.time()
    ssl = X.SpectralSingleLayer(arr, "drift", modes, grid,
                                drift_basis if which == "drift" else weight_basis,
                                device=device, nodes=(ii, jj), design_device="cpu")
    if which == "drift":
        target, offset = np.zeros(len(own)), cfg.cathode_voltage
    else:
        target, offset = (own == len(arr.pad_centres()) // 2).astype(float), 0.0
    train = np.random.default_rng(cfg.numerics.seed + 1).uniform(size=len(own)) < 0.75
    coef, rms, mx = X.fit_on_nodes(ssl, target, offset, train)
    field_ = X.SheetPotential.from_fit(ssl, coef, offset)
    info = dict(solve=which, columns=len(ssl.labels), grid=grid, modes=modes, nodes=int(len(own)),
                rms=rms, max=mx, seconds=time.time() - t0, config=to_dict(cfg), key=step_key(cfg, which),
                cathode_voltage=cfg.cathode_voltage, temperature=cfg.temperature)
    unit = "V" if which == "drift" else ""
    log(f"{which}: {info['columns']} columns, {modes} modes, {len(own)} nodes; held-out fit "
        f"rms {rms:.2e}{unit} max {mx:.2e}{unit}; {info['seconds']:.0f} s")
    del ssl
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return field_, info


def trace(cfg: PixelConfig, drift_field, starts, tick: float, t_max: float, **kw):
    """:func:`firep.pixel.trace` at the configured temperature."""
    from . import pixel as X
    return X.trace(drift_field, starts, tick, t_max, temperature=cfg.temperature, **kw)


def trace_cell(cfg: PixelConfig, drift_field, device: str = "cpu", log=print) -> dict:
    """Trace the launches of one pixel cell through the drift field.  Paths
    end on the pixel conductor; a step into the charged board slides along it.
    Returns a dict of CPU tensors (``t``, ``xyz``, ``arrived``, ``pad``) and
    the launch points."""
    import torch

    loc = cfg.cell_launches()
    p = cfg.paths
    starts = torch.as_tensor(np.column_stack((loc[:, 0], np.full(len(loc), cfg.y_start), loc[:, 1])),
                             device=device, dtype=torch.float64)
    t0 = time.time()
    tr = trace(cfg, drift_field, starts, tick=p.tick, t_max=(p.n_ticks - 1) * p.tick,
               substeps=p.substeps, landing="conductor", slide=True)
    out = dict(t=tr.t.cpu(), xyz=tr.xyz.cpu(), arrived=tr.arrived.cpu(), pad=tr.pad.cpu(),
               launches=loc, seconds=time.time() - t0, config=to_dict(cfg),
               key=step_key(cfg, "paths"))
    ok = torch.isfinite(out["arrived"])
    msg = f"paths: {len(loc)} launches, {int(ok.sum())} arrived"
    if ok.any():
        a = out["arrived"][ok]
        msg += f", drift time {float(a.min()):.2f} to {float(a.max()):.2f} us"
    log(msg + f"; {out['seconds']:.0f} s")
    if not ok.all():
        log(f"WARNING: {int((~ok).sum())} paths did not arrive within "
            f"{(p.n_ticks - 1) * p.tick:g} us; raise paths.n_ticks")
    return out


def quadrant_index(cfg: PixelConfig, cell_launches: np.ndarray) -> np.ndarray:
    """For each quadrant launch, the index of the cell launch at the same point
    of its pixel cell (whose path it reuses, shifted)."""
    p = cfg.chip.pitch
    fold = (cfg.quadrant_launches() + p / 2) % p - p / 2
    return np.array([int(np.argmin(np.hypot(*(cell_launches - f).T))) for f in fold])


def currents(cfg: PixelConfig, weight_field, paths: dict, device: str = "cpu", log=print) -> dict:
    """Charge and current induced on the sensing (centre) pixel for the
    launches over one quadrant of the weighting domain.  Each launch reuses the
    cell path from the same point of the cell, shifted to its pixel.
    ``Q`` is in electrons per tick time, ``I`` in e/us (electron charge -1)."""
    import torch

    from . import pixel as X

    t0 = time.time()
    loc, xyz, arrived = paths["launches"], paths["xyz"], paths["arrived"]
    rel = cfg.quadrant_launches()
    p = cfg.chip.pitch
    idx = quadrant_index(cfg, loc)
    shift = torch.as_tensor(rel - loc[idx])
    full = xyz[idx].clone()
    full[:, :, 0] += shift[:, 0, None]
    full[:, :, 2] += shift[:, 1, None]
    padc = paths["pad"][idx] + shift
    on = (padc.abs() < p / 2).all(1) & torch.isfinite(arrived[idx])
    Q = X.induced_charge(weight_field, full.to(device), arrived[idx].to(device),
                         paths["t"].to(device), on.to(device), chunk_paths=4).cpu().numpy()
    tick = cfg.paths.tick
    I = np.diff(Q, axis=1) / tick
    log(f"currents: {len(rel)} launches over a quadrant, {int(on.sum())} collected on the sensing "
        f"pixel; {time.time() - t0:.0f} s")
    return dict(I=I, Q=Q, on=on.numpy(), launches=rel, t=paths["t"].numpy(),
                t_current=(np.arange(Q.shape[1] - 1) + 0.5) * tick)


def tables(cfg: PixelConfig, cur: dict, paths: dict, outdir: str, log=print) -> list[str]:
    """Write the induced current in pochoir's layout: ``induced_current_e_per_us.npy``,
    an array ``(n*n, ticks - 1)`` in e/us, shaped like pochoir's ``current/induced_current``
    and ``fr_*.npy`` (which are in e/ns: multiply those by 1000 to compare).
    Rows are the launches over one quadrant, x-major (row
    ``i * n + j`` is x index ``i``, z index ``j``), so ``reshape(n, n, -1)``
    gives the impact positions; columns are tick intervals.

    Also writes ``response_<name>_<N>x<N>pixel_tred.npz`` in the format of the
    NDLar response files (e.g. ``response_44_v2a_full_25x25pixel_tred.npz``,
    pochoir_Analysis/save_fr_npz.py): ``response`` (n, n, ticks - 1) float64 in
    e/us, ``[i, j]`` the impact position ((i + 1/2) h, (j + 1/2) h) from the
    sensing pixel's centre, time running forward from the launch;
    ``drift_length`` (the configured drift distance, ``drift.distance``) and ``bin_size`` (h) in
    cm and ``time_tick`` in us, each a 1-element array; ``npath`` (int64,
    impact positions per pitch)."""
    import os

    rel = cur["launches"]
    n = int(round(np.sqrt(len(rel))))
    assert n * n == len(rel)
    grid = rel.reshape(n, n, 2)
    assert np.allclose(grid[:, 0, 0], grid[:, :, 0].T[0]) and np.allclose(grid[0, :, 1], grid[:, :, 1][0])
    I = cur["I"]  # e/us
    path = os.path.join(outdir, "induced_current_e_per_us.npy")
    np.save(path, I)
    nw = cfg.numerics.weighting_pads
    npz = os.path.join(outdir, f"response_{cfg.name}_{nw}x{nw}pixel_tred.npz")
    np.savez(npz, response=np.ascontiguousarray(I.reshape(n, n, -1), dtype=np.float64),
             drift_length=np.array([cfg.drift.distance / 10.0]),
             time_tick=np.array([float(cfg.paths.tick)]),
             bin_size=np.array([cfg.launch_spacing() / 10.0]),
             npath=np.int64(cfg.paths.launches_per_side))
    log(f"table: {I.shape} = ({n} x {n} launches, {I.shape[1]} ticks of {cfg.paths.tick:g} us), e/us; "
        f"x = z = {rel[0, 0]:.4g} ... {rel[-1, 0]:.4g} mm from the sensing pixel's centre; "
        f"{int(cur['on'].sum())} collected on it")
    return [path, npz]
