"""Cold electronics, digitisation and SP filter presets, as Wire-Cell
configures them for each detector.

The electronics response is Wire-Cell's ``Response::coldelec`` (the published
BNL cold-electronics form, ``shaping`` = Tp, cut at 10 us), so a simulation
here and Wire-Cell's agree sample for sample given the same field response.

The SP filters are ``HfFilter`` ``exp(-(f/sigma)^power / 2)``.  Time filters
are in MHz; Wire-Cell evaluates them with ``max_freq`` = 1 MHz taken as the
Nyquist frequency, which is the physical frequency for a 0.5 us tick.  Wire
filters have ``max_freq`` = 1 as "Nyquist", so they act on twice the wire
frequency in cycles per wire: ``exp(-(2 f_w / sigma)^2 / 2)``.  With
``sigma = s / sqrt(pi)`` that is a Gaussian of ``1 / (s sqrt(pi))`` wires.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np

E_FC = 1.602176634e-4  # fC per electron


def coldelec(t: np.ndarray, gain: float = 14.0, shaping: float = 2.2) -> np.ndarray:
    """Wire-Cell ``Response::coldelec`` in mV per fC (``t``, ``shaping`` in us)."""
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


@dataclass
class HfFilter:
    sigma: float  # MHz (time) or Wire-Cell wire units
    power: float = 2.0
    flag: bool = False  # zero the DC bin

    def __call__(self, f: np.ndarray) -> np.ndarray:
        f = np.abs(np.asarray(f, float))
        if self.sigma <= 0:
            out = np.ones_like(f)
        else:
            out = np.exp(-0.5 * (f / self.sigma) ** self.power)
        if self.flag:
            out = np.where(f == 0, 0.0, out)
        return out


@dataclass
class Electronics:
    gain: float = 14.0  # mV/fC
    shaping: float = 2.2  # us, Tp
    tick: float = 0.5  # us, ADC period
    adc_per_mv: float = (2 ** 12 - 1) / 1800.0
    postgain: float = 1.0
    quantize: bool = False

    def kernel(self, dt: float) -> np.ndarray:
        """ADC counts per electron delivered at t = 0, sampled at ``dt``."""
        t = np.arange(int(round(10.0 / dt)) + 2) * dt
        return coldelec(t, self.gain, self.shaping) * E_FC * self.adc_per_mv * self.postgain

    def to_dict(self):
        return asdict(self)


@dataclass
class Filters:
    """The filters of Wire-Cell's "gauss" output: a wire filter per view
    (``Wire_ind`` / ``Wire_col``) and the ``Gaus_wide`` time filter."""

    time: HfFilter = field(default_factory=lambda: HfFilter(0.12, 2.0, False))
    wire_ind: HfFilter = field(default_factory=lambda: HfFilter(0.75 / math.sqrt(math.pi)))
    wire_col: HfFilter = field(default_factory=lambda: HfFilter(10.0 / math.sqrt(math.pi)))

    def wire(self, plane: str, collection: str = "w") -> HfFilter:
        return self.wire_col if plane == collection else self.wire_ind

    def to_dict(self):
        return asdict(self)


def _filters(gaus_wide, wire_ind, wire_col):
    return Filters(time=HfFilter(gaus_wide, 2.0, False),
                   wire_ind=HfFilter(wire_ind / math.sqrt(math.pi)),
                   wire_col=HfFilter(wire_col / math.sqrt(math.pi)))


# Wire-Cell cfg/pgrapher/experiment/<det>/sp-filters.jsonnet (Gaus_wide,
# Wire_ind, Wire_col) and simparams (coldelec 14 mV/fC, 2.2 us; ADC).  The
# Gaus_wide flag (DC bin zeroed) is off: in Wire-Cell the per-ROI baseline
# restores what it removes, and this chain has no ROIs (noise free).
DETECTORS = {
    "pdhd": dict(elec=Electronics(adc_per_mv=(2 ** 14 - 1) / 1400.0),
                 filters=_filters(0.12, 0.75, 10.0)),
    "sbnd": dict(elec=Electronics(adc_per_mv=(2 ** 12 - 1) / 1800.0),
                 filters=_filters(0.10, 1.05, 3.60)),
    "pdvd": dict(elec=Electronics(adc_per_mv=(2 ** 14 - 1) / 1400.0),
                 filters=_filters(0.12, 5.0, 10.0)),
}


def preset(detector: str) -> tuple[Electronics, Filters]:
    d = DETECTORS.get(detector, DETECTORS["pdhd"])
    from copy import deepcopy
    return deepcopy(d["elec"]), deepcopy(d["filters"])
