"""Wire-Cell's 2D deconvolution, noise free (``OmnibusSigProc``
``init_overall_response``, ``decon_2D_init``, ``decon_2D_charge``).

The overall response of wire offset ``o`` is the wire-region-averaged field
response convolved with the electronics on the response tick and then
sampled at the start of every ADC tick.  The data and the response are
Fourier transformed in time and across wires, divided, multiplied by the wire
filter and the time filter, and transformed back.  With the response indexed
circularly by ``o = wire - cell``, the deconvolved charge lands on the cell
and tick where it started; no shifts are needed.

Not modelled (all need noise or are compensated in Wire-Cell): ROIs and
their thresholds, baseline restoration, the per-channel response correction,
and the DC zeroing of ``Gaus_wide`` (``Filters.time.flag``; available).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .elec import Electronics, Filters
from .forward import Frame


@dataclass
class SigProc:
    response: np.ndarray  # (no, nt) region-averaged field response, e/us, on `tick`
    offsets: np.ndarray
    tick: float  # response tick, us
    elec: Electronics
    filters: Filters
    plane: str
    collection: str = "w"
    label: str = ""
    _cache: dict = field(default_factory=dict, repr=False)

    def overall(self) -> np.ndarray:
        """(no, ns) ADC per electron at ADC ticks from t = 0."""
        if "overall" in self._cache:
            return self._cache["overall"]
        ek = self.elec.kernel(self.tick)
        n = self.response.shape[-1] + len(ek)
        nf = 1 << int(math.ceil(math.log2(n)))
        full = np.fft.irfft(np.fft.rfft(self.response, nf, axis=-1) * np.fft.rfft(ek, nf),
                            nf, axis=-1)[:, :n] * self.tick
        r = int(round(self.elec.tick / self.tick))
        out = full[:, ::r]
        self._cache["overall"] = out
        return out

    def time_filter(self, nt: int) -> tuple[np.ndarray, np.ndarray]:
        f = np.fft.fftfreq(nt, self.elec.tick)
        return f, self.filters.time(f)

    def wire_filter(self, nw: int) -> tuple[np.ndarray, np.ndarray]:
        fw = np.fft.fftfreq(nw)  # cycles per wire
        return fw, self.filters.wire(self.plane, self.collection)(2.0 * fw)

    def deconvolve(self, frame: Frame, keep: bool = False):
        """Charge per tick per wire (electrons) on the frame's grid.  With
        ``keep`` also return the spectra (dict) for plotting."""
        adc = frame.adc
        nw, nt = adc.shape
        Ro = self.overall()
        no = len(self.offsets)
        NW = 1 << int(math.ceil(math.log2(nw + no - 1)))
        NT = 1 << int(math.ceil(math.log2(nt + Ro.shape[-1])))
        D = np.zeros((NW, NT))
        D[:nw, :nt] = adc
        R = np.zeros((NW, NT))
        nr = min(Ro.shape[-1], NT)
        for io, o in enumerate(self.offsets):
            R[int(o) % NW, :nr] += Ro[io, :nr]
        Dh = np.fft.fft2(D)
        Rh = np.fft.fft2(R)
        _, Ft = self.time_filter(NT)
        _, Fw = self.wire_filter(NW)
        with np.errstate(divide="ignore", invalid="ignore"):
            S = Dh / Rh
        S[~np.isfinite(S)] = 0.0
        Sf = S * Fw[:, None] * Ft[None, :]
        s = np.real(np.fft.ifft2(Sf))[:nw, :nt]
        if not keep:
            return s
        return s, dict(D=Dh, R=Rh, S=Sf, Fw=Fw, Ft=Ft, NW=NW, NT=NT,
                       fw=np.fft.fftfreq(NW), ft=np.fft.fftfreq(NT, self.elec.tick))


def from_sampled(sr, elec: Electronics, filters: Filters, collection: str = "w",
                 label: str = "") -> SigProc:
    """SP whose response is ``sr``'s wire-region average."""
    return SigProc(response=sr.region_average(), offsets=sr.offsets, tick=sr.table.tick,
                   elec=elec, filters=filters, plane=sr.table.plane, collection=collection,
                   label=label or f"{sr.table.label}:{sr.scheme.name}")
