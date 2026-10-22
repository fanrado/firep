"""SBND detector and liquid-argon constants shared by the diffusion demo.

Coordinates follow firep: ``y`` is the drift axis (toward the cathode), ``x``
runs across the collection (Y, called W here as in Wire-Cell) wires, ``z``
along them.  In SBND's own frame the drift axis is x, the Y wires are
vertical (along SBND y) and the beam is along SBND z, so firep (x, y, z) =
SBND (z, |x|, y) near one anode.

Lengths mm, times us, potentials V, fields V/mm unless stated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
DRIFT_CONFIG = DEMO / "configs" / "sbnd-drift.yaml"

PITCH = 3.0
RADIUS = 0.075
# Wire angles from the collection wires (firep: degrees from +z about y).
ANGLES = {"u": -60.0, "v": 60.0, "w": 0.0}
PLANES = ["u", "v", "w"]
# U/V crossing period along a Y wire: p / sin 60.
PERIOD = PITCH / math.sin(math.radians(60.0))
# Lattice registration.  With planes at 0 and +-60 deg, n_U + n_V = n_Y, so
# translations leave one combination of the wire offsets invariant,
# delta = o_U + o_V - o_Y (mod p), and the U-V crossings sit delta (mod p)
# from a Y wire.  delta = 0 puts every U-V crossing on a Y wire (triple
# crossings).  Measured from the U-V wire intersections of Wire-Cell's
# sbnd-wires-geometry-v0206, both anodes, over the whole face: every
# crossing is 1.498 mm (1.492-1.502) from the nearest Y wire, i.e. halfway
# between Y wires (pair-wise crossings).  An earlier estimate from wire
# offsets modulo the pitch (1.588 mm) accumulated the pitch round-off over
# ~1000 wires and is superseded.
DELTA_SBND = 1.498
RESPONSE_PLANE = 100.0           # mm from the collection plane (Wire-Cell)
DRIFT_LENGTH = 2016.0            # Y plane to cathode face [mm]

# ---------------------------------------------------------------------------
# Run conditions.  A run is the cathode voltage plus the three wire biases.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    name: str
    cathode: float = -100000.0
    bias: dict = field(default_factory=lambda: {"u": -200.0, "v": 0.0, "w": 430.0})
    mesh_gap: float = 3.0         # ASSUMED Y-to-mesh distance [mm]
    temperature: float = 88.4     # K (Wire-Cell's SBND drift speed assumes 88.4 K)
    delta: float = DELTA_SBND     # lattice registration [mm], see DELTA_SBND
    length: float = DRIFT_LENGTH  # Y plane to cathode [mm]
    # Drift-speed law (speed_function): the global-fit table that Garfield
    # and garfield-sbnd-v1 use (89 K).  Walkowiak's parameterisation is fitted
    # above 0.5 kV/cm and runs 4-14% high at 400-275 V/cm.
    speed: str = "table:89k"

    @property
    def nominal_field(self) -> float:
        """Cathode-gap field in V/cm if the anode were one plane at 0 V."""
        return -self.cathode / (self.length / 10.0)


RUNS = {
    "nominal": Run("nominal"),
    # SBND runs at lower cathode HV, nominal wire biases (user, 2026-10-22):
    # -100 kV (500 V/cm, "nominal"), -80, -65 and -55 kV (400, 325, 275 V/cm).
    "hv80": Run("hv80", cathode=-80000.0),
    "hv65": Run("hv65", cathode=-65000.0),
    "hv55": Run("hv55", cathode=-55000.0),
    # Comparison: U-V crossings on the Y wires.
    "triple": Run("triple", delta=0.0),
    # Yichen Li's Garfield cell behind wire-cell-data garfield-sbnd-v1
    # (cell_sbnd_run.gar, 2022-04-15): aligned planes, ground plane 20 mm
    # below Y, cathode plane 204 mm above Y at -10 kV.
    "gfgeom": Run("gfgeom", cathode=-10000.0, mesh_gap=20.0, length=204.0, delta=0.0),
}


def run_from_spec(spec: str) -> Run:
    """``nominal`` or ``name:cathode=-80000,w=430,u=-200,v=0,mesh=3,T=88.4``."""
    if ":" not in spec:
        return RUNS[spec]
    name, rest = spec.split(":", 1)
    r = RUNS.get(name, Run(name))
    kw, bias = {}, dict(r.bias)
    for item in rest.split(","):
        k, v = item.split("=")
        v = float(v)
        if k in bias:
            bias[k] = v
        elif k == "cathode":
            kw["cathode"] = v
        elif k == "mesh":
            kw["mesh_gap"] = v
        elif k == "T":
            kw["temperature"] = v
        elif k == "delta":
            kw["delta"] = v
        elif k == "length":
            kw["length"] = v
        else:
            raise KeyError(k)
    return replace(r, name=name, bias=bias, **kw)


def config_sets(run: Run) -> list[str]:
    """firep --set overrides that turn configs/sbnd-drift.yaml into ``run``."""
    idx = {"u": 0, "v": 1, "w": 2}
    s = [f"domain.boundaries.yhi.potential={run.cathode}",
         f"domain.bounds.y=[{-run.mesh_gap},{run.length}]"]
    s += [f"electrodes.{idx[k]}.bias={v}" for k, v in run.bias.items()]
    return s


def load_config(run: Run):
    from firep import config as C
    return C.load_with_overrides(str(DRIFT_CONFIG), tuple(config_sets(run)))


def planes_and_faces(run: Run, angles: dict | None = None):
    """firep.crossed PlaneSpecs (at ``angles``, default the real stereo
    angles; V offset by the run's ``delta``) and the ``(ylo, yhi, v_ground,
    v_cathode)`` faces."""
    from firep import crossed as X
    cfg = load_config(run)
    a = ANGLES if angles is None else angles
    off = {"u": 0.0, "v": run.delta, "w": 0.0}
    return X.planes_from_config(cfg, angles=a, offsets=off), X.faces_from_config(cfg)


# ---------------------------------------------------------------------------
# Liquid-argon transport.
# ---------------------------------------------------------------------------


def walkowiak_speed(e_v_per_mm, temperature):
    """Drift speed [mm/us] (firep's default; Walkowiak NIM A 449 (2000) 288)."""
    from firep.response import walkowiak_speed as w
    return w(np.asarray(e_v_per_mm) * 1e-2, temperature)


GARFIELD_GAS = "/nfs/data/1/bviren/garfield-yichen/yichen/garfield-build/gas_file"
TORR_PER_BAR = 750.062


def table_speed(path):
    """Speed function [mm/us] of field [V/mm] from a Garfield e/p drift table
    (E/p in V/cm/Torr at 1 bar, v in cm/us), quadratic-ish via linear interp
    in the table, linear extrapolation as Garfield's gas deck asks."""
    d = np.loadtxt(path)
    ep, v = d[:, 0] * TORR_PER_BAR / 10.0, d[:, 1] * 10.0      # V/mm, mm/us

    def speed(e_v_per_mm):
        e = np.asarray(e_v_per_mm, dtype=float)
        out = np.interp(e, ep, v)
        hi = e > ep[-1]
        out = np.where(hi, v[-1] + (e - ep[-1]) * (v[-1] - v[-2]) / (ep[-1] - ep[-2]), out)
        lo = e < ep[0]
        return np.where(lo, v[0] * e / ep[0], out)
    return speed


def speed_function(spec, temperature):
    """``walkowiak`` or ``table:NAME`` (a file in GARFIELD_GAS or a path)."""
    if spec == "walkowiak":
        return lambda e: walkowiak_speed(e, temperature)
    name = spec.split(":", 1)[1]
    path = name if "/" in name else f"{GARFIELD_GAS}/table_{name}.txt"
    return table_speed(path)


def run_speed(run, e_v_per_mm):
    """Drift speed [mm/us] of a run's speed law at field e [V/mm]."""
    return speed_function(run.speed, run.temperature)(e_v_per_mm)


def li_mobility(e_v_per_mm, temperature=87.0):
    """Electron mobility [cm^2/V/s], Li et al. NIM A 816 (2016) 160 (BNL)."""
    E = np.maximum(np.asarray(e_v_per_mm, dtype=float) * 1e-2, 1e-9)   # kV/cm
    a0, a1, a2, a3, a4, a5, T0 = 551.6, 7158.3, 4440.43, 4.29, 43.63, 0.2053, 89.0
    num = a0 + a1 * E + a2 * E ** 1.5 + a3 * E ** 2.5
    den = 1 + (a1 / a0) * E + a4 * E ** 2 + a5 * E ** 3
    return num / den * (temperature / T0) ** -1.5


def li_eps_long(e_v_per_mm, temperature=87.0):
    """Longitudinal characteristic energy eps_L = D_L / mu [V], Li et al."""
    E = np.maximum(np.asarray(e_v_per_mm, dtype=float) * 1e-2, 1e-9)
    b0, b1, b2, b3, T1 = 0.0075, 742.9, 3269.6, 31678.2, 87.0
    return (b0 + b1 * E + b2 * E ** 2) / (1 + (b1 / b0) * E + b3 * E ** 2) * temperature / T1


def li_dlong(e_v_per_mm, temperature=87.0):
    """D_L [cm^2/s] = mu eps_L (Li et al.)."""
    return li_mobility(e_v_per_mm, temperature) * li_eps_long(e_v_per_mm, temperature)


CM2S = 1e-4           # cm^2/s -> mm^2/us


# ---------------------------------------------------------------------------
# Electronics and digitisation, as Wire-Cell's SBND configuration has them.
# ---------------------------------------------------------------------------

GAIN = 14.0           # mV/fC
SHAPING = 2.2         # us, Wire-Cell's "shaping" = Tp of the cold-electronics function
TICK = 0.5            # us
ADC_PER_MV = (2 ** 12 - 1) / 1800.0
POSTGAIN = 1.0
E_FC = 1.602176634e-4


def coldelec(t, gain=GAIN, shaping=SHAPING):
    """Wire-Cell's Response::coldelec, in mV per fC delivered at t = 0
    (the published form, including its 10 us cut and peak scaling)."""
    t = np.asarray(t, dtype=float)
    x = t / shaping
    g = gain * 10 * 1.012
    e1, e2, e3 = np.exp(-2.94809 * x), np.exp(-2.82833 * x), np.exp(-2.40318 * x)
    c1, s1 = np.cos(1.19361 * x), np.sin(1.19361 * x)
    c2, s2 = np.cos(2.38722 * x), np.sin(2.38722 * x)
    c3, s3 = np.cos(2.5928 * x), np.sin(2.5928 * x)
    c4, s4 = np.cos(5.18561 * x), np.sin(5.18561 * x)
    r = (4.31054 * e1 - 2.6202 * e2 * c1 - 2.6202 * e2 * c1 * c2
         + 0.464924 * e3 * c3 + 0.464924 * e3 * c3 * c4
         + 0.762456 * e2 * s1 - 0.762456 * e2 * c2 * s1 + 0.762456 * e2 * c1 * s2
         - 2.6202 * e2 * s1 * s2 - 0.327684 * e3 * s3 + 0.327684 * e3 * c4 * s3
         - 0.327684 * e3 * c3 * s4 + 0.464924 * e3 * s3 * s4) * g
    return np.where((t > 0) & (t < 10.0), r, 0.0)


def elec_kernel(dt, gain=GAIN, shaping=SHAPING):
    """Impulse response sampled on ``dt``: ADC counts per electron per unit
    current-sample (convolve with a current in e/us times dt)."""
    t = np.arange(int(round(10.0 / dt)) + 1) * dt
    return coldelec(t, gain, shaping) * E_FC * ADC_PER_MV * POSTGAIN
