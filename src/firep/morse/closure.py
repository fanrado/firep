"""Closure: does splat with the Morse smearing reproduce sim + SP?

For each diffusion width pair (``sigma_L`` in us, ``sigma_T`` in mm) a
Gaussian depo is placed at each of ``nimp`` positions evenly across one full
pitch (3D tables are not mirror symmetric), run through the case's
simulation and SP, and compared with DepoFluxSplat's prediction: a Gaussian
of ``sigma_L^2 + (smear_long T)^2`` and ``sigma_T^2 + (smear_tran p)^2``
integrated over each tick and each wire's pitch interval.

Widths are measured the same way on both: a bin-integrated Gaussian fitted to
the channel-summed waveform (time) and to the time-summed wire profile
(transverse) of the sum over the positions, i.e. charge spread evenly across
the pitch, as an ensemble of tracks has it (per-position medians are kept as
``*_median``).  The 2D residual ``|sim+SP - splat| / |splat|`` (L2 over the
frame) is reported too.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import forward as F
from . import fit as Fi
from .run import Case, CaseResult, run_case
from . import tables as T
from . import sp as S


def _binint(center, sigma, edges):
    from scipy.special import erf
    s = max(sigma, 1e-9) * math.sqrt(2)
    c = 0.5 * (1 + erf((edges - center) / s))
    return np.diff(c)


def splat_image(X, t0, sig_x, sig_t, pitch, tick, wires, nt):
    """Charge fraction per (wire, tick)."""
    we = (np.arange(wires[0], wires[1] + 2) - 0.5) * pitch
    te = np.arange(nt + 1) * tick
    return np.outer(_binint(X, sig_x, we), _binint(t0, sig_t, te))


def _width(wave):
    pk = int(np.argmax(wave))
    return Fi.binned_sigma(wave, max(pk - 12, 0), pk + 13, pk)


@dataclass
class Closure:
    case: Case
    smear: dict  # plane -> (smear_long ticks, smear_tran pitches)
    sig_l: list[float]
    sig_t: list[float]
    rows: list[dict] = field(default_factory=list)
    examples: dict = field(default_factory=dict, repr=False)

    def to_dict(self):
        return dict(case=self.case.to_dict(), label=self.case.label(), smear=self.smear,
                    sig_l=self.sig_l, sig_t=self.sig_t, rows=self.rows)


def run_closure(case: Case, morse: CaseResult | None = None, sig_l=(0.0, 0.5, 1.0, 2.0),
                sig_t=(0.0, 1.0, 2.0, 4.0), nimp: int = 10, example=(1.0, 2.0)) -> Closure:
    morse = morse or run_case(case, keep=False)
    el, fl = case.electronics()
    out = Closure(case=case, smear={p.plane: (p.smear_long, p.smear_tran) for p in morse.planes},
                  sig_l=list(sig_l), sig_t=list(sig_t))
    pat = case.pattern_obj()
    for pr in morse.planes:
        plane = pr.plane
        truth = T.load_table(case.table_spec("truth"), plane)
        sp_tab = truth if not case.sp_table else T.load_table(case.table_spec("sp"), plane)
        sim = T.PathScheme.parse(case.sim_scheme).sample(truth)
        proc = S.from_sampled(T.PathScheme.parse(case.sp_scheme).sample(sp_tab), el, fl)
        p, tick = truth.pitch, el.tick
        sl, st = pr.smear_long, pr.smear_tran
        for sL in sig_l:
            for sT in sig_t:
                acc = dict(lm=0, ls=0, tm=0, ts=0)
                per = dict(lm=[], ls=[], tm=[], ts=[])
                l2 = []
                for k in range(nimp):
                    X = (k + 0.5) / nimp * p - 0.5 * p
                    dep = F.Depos.make(X=X, Z=0.0, T=pat.t0, Q=1.0, sx=sT, st=sL)
                    fr = F.simulate(dep, sim, el, case.time_mode, wires=(-case.wires, case.wires))
                    m = proc.deconvolve(fr)
                    s = splat_image(X, pat.t0, math.hypot(sT, st * p), math.hypot(sL, sl * tick), p, tick,
                                    (-case.wires, case.wires), m.shape[1])
                    for key, arr in (("lm", m.sum(axis=0)), ("ls", s.sum(axis=0)),
                                     ("tm", m.sum(axis=1)), ("ts", s.sum(axis=1))):
                        acc[key] = acc[key] + arr
                        per[key].append(_width(arr))
                    l2.append(float(np.linalg.norm(m - s) / np.linalg.norm(s)))
                    if k == 0 and (sL, sT) == tuple(example):
                        out.examples[plane] = dict(simsp=m, splat=s, wires=fr.wires, t=fr.t, X=X)
                # ensemble: widths of the sums over positions (charge spread
                # evenly over the pitch, as tracks average it); per-position
                # medians as a diagnostic
                w2 = {k: (_width(v) or np.nan) ** 2 for k, v in acc.items()}
                med = {k: float(np.nanmedian(np.square(np.array(v, float)))) for k, v in per.items()}
                out.rows.append(dict(plane=plane, sig_l=sL, sig_t=sT,
                                     long2_simsp=w2["lm"], long2_splat=w2["ls"],
                                     tran2_simsp=w2["tm"], tran2_splat=w2["ts"],
                                     d_long2=w2["lm"] - w2["ls"], d_tran2=w2["tm"] - w2["ts"],
                                     d_long2_median=med["lm"] - med["ls"], d_tran2_median=med["tm"] - med["ts"],
                                     l2=float(np.mean(l2)), l2_max=float(np.max(l2))))
    return out


def closure_figures(cl: Closure):
    from .plots import _mpl, SERIES, INK, PLANE_COLOR, _sym
    plt, div, seq = _mpl()
    figs = []
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for pl in "uvw":
        rows = [r for r in cl.rows if r["plane"] == pl]
        if not rows:
            continue
        col = PLANE_COLOR[pl]
        for j, sT in enumerate(cl.sig_t):
            rr = [r for r in rows if r["sig_t"] == sT]
            ax[0].plot([r["sig_l"] for r in rr], [r["d_long2"] for r in rr], color=col, marker="o",
                       ms=3 + j, lw=1, alpha=0.4 + 0.6 * (j + 1) / len(cl.sig_t),
                       label=pl.upper() if j == len(cl.sig_t) - 1 else None)
        for j, sL in enumerate(cl.sig_l):
            rr = [r for r in rows if r["sig_l"] == sL]
            ax[1].plot([r["sig_t"] for r in rr], [r["d_tran2"] for r in rr], color=col, marker="o",
                       ms=3 + j, lw=1, alpha=0.4 + 0.6 * (j + 1) / len(cl.sig_l))
            ax[2].plot([r["sig_t"] for r in rr], [r["l2"] for r in rr], color=col, marker="o",
                       ms=3 + j, lw=1, alpha=0.4 + 0.6 * (j + 1) / len(cl.sig_l))
    ax[0].axhline(0, color=INK, lw=0.6)
    ax[1].axhline(0, color=INK, lw=0.6)
    ax[0].set_xlabel("sigma_L [us]  (marker size: sigma_T)")
    ax[0].set_ylabel("sigma^2(sim+SP) - sigma^2(splat) [tick^2]")
    ax[0].set_title("longitudinal width residual")
    ax[0].legend(title="plane")
    ax[1].set_xlabel("sigma_T [mm]  (marker size: sigma_L)")
    ax[1].set_ylabel("sigma^2(sim+SP) - sigma^2(splat) [wire^2]")
    ax[1].set_title("transverse width residual")
    ax[2].set_xlabel("sigma_T [mm]  (marker size: sigma_L)")
    ax[2].set_ylabel("|sim+SP - splat| / |splat|")
    ax[2].set_title("2D frame residual (L2)")
    fig.suptitle(f"{cl.case.label()}\nclosure: splat with Morse smearing vs sim+SP", color=INK)
    figs.append(fig)
    if cl.examples:
        n = len(cl.examples)
        fig, ax = plt.subplots(n, 3, figsize=(11, 2.6 * n + 0.6), squeeze=False, constrained_layout=True)
        for i, (pl, ex) in enumerate(cl.examples.items()):
            m, s = ex["simsp"], ex["splat"]
            lo, hi = _sym(np.array([m, s]))
            for j, (arr, ttl) in enumerate(((m, "sim+SP"), (s, "splat"), (m - s, "difference"))):
                a = ax[i, j]
                im = a.imshow(arr, aspect="auto", origin="lower", cmap=div, vmin=lo, vmax=hi,
                              extent=(ex["t"][0], ex["t"][-1], ex["wires"][0] - 0.5, ex["wires"][-1] + 0.5))
                a.set_xlim(cl.case.pattern_obj().t0 - 8, cl.case.pattern_obj().t0 + 8)
                a.set_ylim(-5.5, 5.5)
                a.grid(False)
                a.set_title(f"{pl.upper()}: {ttl}")
                a.set_xlabel("time [us]")
                a.set_ylabel("electrode")
            fig.colorbar(im, ax=ax[i, :], shrink=0.9)
        fig.suptitle(f"{cl.case.label()}\nexample depo (first position)", color=INK)
        figs.append(fig)
    return figs
