"""Forward model of an isochronous track on one SBND collection wire.

A straight track at fixed drift distance L (so every electron starts at the
same time), crossing the Y wires at any angle in the wire plane, deposits a
charge that is uniform across the Y pitch.  The charge one Y wire collects
is then the sum over every wire offset of the per-electron response, taken
over a full pitch of start positions (fr.py's supercell makes that sum
exact).  In the crossed geometry the U/V pattern differs from cell to cell,
which the lattice symmetry (x + p, z + P/2) ~ (x, z) folds back onto one
cell.  Ingredients, in order:

* bulk drift from L to the response plane (100 mm) at constant speed ``v``
  with constant ``D_L``, ``D_T``: a Gaussian in time of variance
  ``2 D_L t_d / v^2`` and a Gaussian in z (along the Y wire) of variance
  ``2 D_T t_d``, ``t_d = (L - 100 mm) / v`` (what Wire-Cell simulates);
* optionally ("in-cell diffusion") the extra time variance each path picks
  up inside the last 100 mm, ``int 2 D_L(E) / v(E)^2 dt``, with D_L(E)
  scaled from Li et al. to the bulk value;
* the field response (fr.py), the SBND cold electronics (Wire-Cell's
  coldelec, 14 mV/fC, Tp 2.2 us) and 0.5 us sampling at a random phase.

Times on the output waveform are measured from the track time (t = 0 when
the electrons are at L).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

import sbnd


@dataclass
class Transport:
    d_long: float = 4.0       # cm^2/s  (Wire-Cell SBND simulation)
    d_tran: float = 8.8       # cm^2/s
    speed: float | None = None   # mm/us; None: Walkowiak at the run's bulk field
    incell: bool = False      # add diffusion inside the last 100 mm


class FieldResponse:
    """Per-electron collection responses from fr.py, folded for line sources."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(d["meta"]))
        self.path = str(path)
        self.model = self.meta["model"]
        self.tick = float(self.meta["tick"])
        nu, nz = (int(v) for v in d["shape"])
        self.u, self.z = d["u"], d["z"]
        self.nu, self.nz = nu, nz
        self.koff = d["koff"]
        Q = d["Q"].astype(float).reshape(nu, nz, len(self.koff), -1)
        self.y = d["y"].astype(float).reshape(nu, nz, -1)
        self.emag = d["emag"].astype(float).reshape(nu, nz, -1)
        self.label = d["label"].reshape(nu, nz)
        self.time = d["time"]
        # current per electron on each wire offset, e/us
        self.cur = np.diff(Q, axis=-1) / self.tick
        self.line = self._fold()                      # (nz, nt): line source at height z
        self.bulk_field = float(self.emag[:, :, 0].mean())
        self.speed_spec = self.meta.get("speed", "walkowiak")

    def _fold(self):
        """Wire-0 current from a uniform line of one electron per pitch at
        every height z: sum_m mean_u cur[u, z - m P/2, k=-m]."""
        nu, nz, nk, nt = self.cur.shape
        out = np.zeros((nz, nt))
        half = nz // 2 if nz > 1 else 0
        for ik, k in enumerate(self.koff):
            m = -int(k)
            shift = (m * half) % max(nz, 1)
            src = self.cur[:, :, ik, :].mean(axis=0)  # (nz, nt)
            out += np.roll(src, shift, axis=0)         # out[j] += src[j - m*half]
        return out

    def line_response(self, sigma_z=0.0):
        """Line response averaged over z with a Gaussian of ``sigma_z`` (mm,
        periodic in P) and over the track height uniformly when
        ``sigma_z`` is None.  Returns the (nt,) current per electron/pitch."""
        if self.nz == 1:
            return self.line[0]
        if sigma_z is None:
            return self.line.mean(axis=0)
        raise NotImplementedError("use line_at")

    def line_at(self, z0=0.0, sigma_z=0.0):
        """Line response for a track at height z0 with transverse spread
        sigma_z (periodic images summed)."""
        if self.nz == 1:
            return self.line[0]
        P = sbnd.PERIOD
        d = (self.z - z0 + 0.5 * P) % P - 0.5 * P
        if sigma_z < 1e-6:
            w = np.zeros(self.nz)
            w[np.argmin(np.abs(d))] = 1.0
        else:
            ks = np.arange(-5, 6)
            w = np.exp(-0.5 * ((d[:, None] + ks[None, :] * P) / sigma_z) ** 2).sum(axis=1)
            w /= w.sum()
        return w @ self.line

    def incell_variance(self, dl_bulk, temperature):
        """Per-path time variance accrued inside the cell, int 2 D_L(E)/v^2 dt
        [us^2], D_L(E) = dl_bulk * Li(E)/Li(E_bulk); averaged over paths."""
        E = np.nan_to_num(self.emag, nan=0.0)
        alive = self.emag == self.emag
        v = sbnd.speed_function(self.speed_spec, temperature)(E)
        scale = dl_bulk / sbnd.li_dlong(self.bulk_field)
        dl = sbnd.li_dlong(E) * scale * sbnd.CM2S                    # mm^2/us
        rate = np.where(alive & (v > 0), 2 * dl / np.maximum(v, 1e-9) ** 2, 0.0)
        return rate.sum(axis=-1) * self.tick                          # (nu, nz)


def gaussian_kernel(sigma, dt):
    if sigma < 0.5 * dt / 3:
        return np.array([1.0])
    n = int(math.ceil(6 * sigma / dt))
    t = np.arange(-n, n + 1) * dt
    k = np.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def bulk_speed(fr: FieldResponse, tr: Transport, temperature):
    """Bulk drift speed [mm/us]: the transport's, or the response's own
    speed law at its drift field."""
    if tr.speed:
        return tr.speed
    return float(sbnd.speed_function(getattr(fr, "speed_spec", "walkowiak"), temperature)(fr.bulk_field))


def waveform(fr: FieldResponse, L, tr: Transport, temperature, z0=0.0, nelec=1.0,
             phase=0.0, pad=40.0):
    """Analog (ADC-unit, before rounding) waveform for a line source at drift
    distance L [mm].  Returns (t_fine, wf_fine, t_adc, adc)."""
    v = bulk_speed(fr, tr, temperature)
    td = max(L - sbnd.RESPONSE_PLANE, 0.0) / v
    sig_t = math.sqrt(2 * tr.d_long * sbnd.CM2S * td) / v
    sig_z = math.sqrt(2 * tr.d_tran * sbnd.CM2S * td)
    cur = fr.line_at(z0, sig_z)
    dt = fr.tick
    var = sig_t ** 2
    if tr.incell:
        var += float(fr.incell_variance(tr.d_long, temperature).mean())
    g = gaussian_kernel(math.sqrt(var), dt)
    ek = sbnd.elec_kernel(dt)
    npad = int(pad / dt)
    x = np.concatenate([np.zeros(npad), cur, np.zeros(npad + len(ek))]) * dt * nelec
    y = np.convolve(np.convolve(x, g, mode="same"), ek)[: len(x)]
    t = (np.arange(len(x)) - npad) * dt + td
    # sample at 0.5 us with a phase
    ta = np.arange(math.ceil((t[0] - phase) / sbnd.TICK), math.floor((t[-1] - phase) / sbnd.TICK)) * sbnd.TICK + phase
    adc = np.interp(ta, t, y)
    return t, y, ta, adc


# ---------------------------------------------------------------------------
# width estimators
# ---------------------------------------------------------------------------


def _window(t, a, before, after):
    ip = int(np.argmax(a))
    sel = (t >= t[ip] - before) & (t <= t[ip] + after)
    return t[sel], a[sel]


def width_rms(t, a, before=8.0, after=12.0):
    tt, aa = _window(t, a, before, after)
    w = aa.sum()
    m = (tt * aa).sum() / w
    return math.sqrt(max(((tt - m) ** 2 * aa).sum() / w, 0.0))


def width_fwhm(t, a):
    ip = int(np.argmax(a))
    h = 0.5 * a[ip]
    i = ip
    while i > 0 and a[i] > h:
        i -= 1
    j = ip
    while j < len(a) - 1 and a[j] > h:
        j += 1
    tl = np.interp(h, [a[i], a[i + 1]], [t[i], t[i + 1]])
    tr = np.interp(h, [a[j], a[j - 1]], [t[j], t[j - 1]])
    return (tr - tl) / (2 * math.sqrt(2 * math.log(2)))


def width_gaus(t, a, frac=0.1):
    """Least-squares Gaussian fit to the samples above ``frac`` of the peak
    on the contiguous pulse (as a hit finder would)."""
    from scipy.optimize import curve_fit
    ip = int(np.argmax(a))
    h = frac * a[ip]
    i = ip
    while i > 0 and a[i - 1] > h:
        i -= 1
    j = ip
    while j < len(a) - 1 and a[j + 1] > h:
        j += 1
    tt, aa = t[i:j + 1], a[i:j + 1]
    p0 = (a[ip], t[ip], max(width_fwhm(t, a), 0.3))
    f = lambda x, A, m, s: A * np.exp(-0.5 * ((x - m) / s) ** 2)
    try:
        p, _ = curve_fit(f, tt, aa, p0=p0, maxfev=4000)
        return abs(p[2])
    except Exception:
        return float("nan")


ESTIMATORS = {"rms": width_rms, "gaus": width_gaus, "fwhm": width_fwhm}


# ---------------------------------------------------------------------------
# Wire-Cell's Garfield response (what SBND simulates and deconvolves with)
# ---------------------------------------------------------------------------

GARFIELD = "/home/bviren/dune/xerosere/reference/wire-cell-data/garfield-sbnd-v1.json.bz2"


class GarfieldResponse:
    """Collection line response of a Wire-Cell field-response file.

    Paths cover one half pitch (6 points, 0.1 pitch apart) on one side of
    every wire; mirror symmetry supplies the other halves, so the line
    integral per pitch is (2/p) sum_groups trapezoid(paths).  Sign flipped
    to firep's (electron collected = +1)."""

    def __init__(self, path=GARFIELD, plane=2):
        import bz2
        d = json.load(bz2.open(path))["FieldResponse"]
        pl = d["planes"][plane]["PlaneResponse"]
        cur = np.array([p["PathResponse"]["current"]["array"]["elements"] for p in pl["paths"]])
        ng = len(pl["paths"]) // 6
        w = np.tile([0.5, 1, 1, 1, 1, 0.5], ng) * 0.1 * float(pl["pitch"])   # mm
        self.tick = float(d["period"]) * 1e-3                                   # us
        # e/ns -> e/us, electron = -1 -> +1
        self.line_cur = -(2.0 / float(pl["pitch"])) * (w[:, None] * cur).sum(axis=0) * 1e3
        self.speed = float(d["speed"]) * 1e3
        self.model = "garfield"
        self.nz = 1
        self.path = path
        # drift field [V/mm]: sets the bulk speed of a simulation with this
        # response; files made by garfield_sbnd.py record their run's field
        meta = json.load(bz2.open(path)).get("meta", {}) if path != GARFIELD else {}
        self.bulk_field = (meta.get("drift_field") or 496.6) / 10.0
        self.speed_spec = "table:89k"         # Garfield's gas deck (Sec. garfield)

    def line_at(self, z0=0.0, sigma_z=0.0):
        return self.line_cur

    def incell_variance(self, dl_bulk, temperature):
        return np.zeros(1)


def load_response(spec):
    """``garfield`` (wire-cell-data garfield-sbnd-v1), a Wire-Cell
    response file (.json.bz2, e.g. from garfield_sbnd.py) or an fr.py npz."""
    if spec == "garfield":
        return GarfieldResponse()
    if spec.endswith(".json.bz2"):
        return GarfieldResponse(spec)
    return FieldResponse(spec)


def ensemble(fr):
    """Line response averaged over track height (uniform), which is what a
    sample of tracks at random heights gives; independent of D_T."""
    if fr.nz == 1:
        return fr.line_at()
    return fr.line.mean(axis=0)


def waveform_ens(fr, L, tr: Transport, temperature, nelec=1.0, phase=0.0, pad=40.0,
                 sig_t_override=None):
    """As :func:`waveform` for the height-averaged line response."""
    v = bulk_speed(fr, tr, temperature)
    td = max(L - sbnd.RESPONSE_PLANE, 0.0) / v
    var = 2 * tr.d_long * sbnd.CM2S * td / v ** 2
    if sig_t_override is not None:
        var = sig_t_override ** 2
    if tr.incell:
        var += float(fr.incell_variance(tr.d_long, temperature).mean())
    cur = ensemble(fr)
    dt = fr.tick
    g = gaussian_kernel(math.sqrt(var), dt)
    ek = sbnd.elec_kernel(dt)
    npad = int(pad / dt)
    x = np.concatenate([np.zeros(npad), cur, np.zeros(npad + len(ek))]) * dt * nelec
    y = np.convolve(np.convolve(x, g, mode="same"), ek)[: len(x)]
    t = (np.arange(len(x)) - npad) * dt + td
    ta = np.arange(math.ceil((t[0] - phase) / sbnd.TICK),
                   math.floor((t[-1] - phase) / sbnd.TICK)) * sbnd.TICK + phase
    return t, y, ta, np.interp(ta, t, y)


# ---------------------------------------------------------------------------
# Signal processing: 1D deconvolution of the line response
# ---------------------------------------------------------------------------

GAUS_WIDE = 0.10      # MHz, SBND sp-filters.jsonnet Gaus_wide


def sp_kernel(fr, nfft):
    """Line response x electronics per electron/pitch, in ADC per tick,
    sampled at the ADC period (current integrated over each tick)."""
    dt = fr.tick
    cur = ensemble(fr)
    m = int(round(sbnd.TICK / dt))
    n = (len(cur) // m) * m
    q = cur[:n].reshape(-1, m).sum(axis=1) * dt            # electrons per ADC tick
    ek = sbnd.elec_kernel(sbnd.TICK)
    r = np.convolve(q, ek)
    out = np.zeros(nfft)
    out[: min(len(r), nfft)] = r[:nfft]
    return out


def deconvolve(adc, fr_sp, sigma_mhz=GAUS_WIDE, nfft=2048, flag=False):
    """Charge per tick from ADC samples: IFFT[M R^-1 F], F the HfFilter
    exp(-(f/sigma)^2/2).  Wire-Cell sets ``flag`` (zero at f = 0) and later
    restores a baseline per ROI; zeroing the DC bin alone subtracts a
    constant over the FFT window and biases widths, so it is off here."""
    M = np.fft.rfft(adc, nfft)
    R = np.fft.rfft(sp_kernel(fr_sp, nfft))
    f = np.fft.rfftfreq(nfft, sbnd.TICK)                     # MHz
    F = np.exp(-0.5 * (f / sigma_mhz) ** 2)
    if flag:
        F[0] = 0.0
    return np.fft.irfft(M / R * F, nfft)[: len(adc)]
