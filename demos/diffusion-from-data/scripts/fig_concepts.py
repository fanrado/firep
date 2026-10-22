#!/usr/bin/env python3
"""Concept figures: the SBND anode and the selected track, the three
geometry models, the simulation and analysis chain, example waveforms.

    fig_concepts.py FIGDIR [--frdir runs/fr]

Writes FIGDIR/geometry.pdf, models.pdf, chain.pdf, waveforms.pdf,
gaussianity.pdf and tab-gaussianity.tex.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Ellipse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward as F  # noqa: E402
import sbnd  # noqa: E402
from style import plt, WIRE, INK, MUTED, MESH, SERIES, MODEL, MODEL_LABEL  # noqa: E402

P = sbnd.PITCH
PER = sbnd.PERIOD
YP = {"u": 6.0, "v": 3.0, "w": 0.0}
NAME = {"u": "U", "v": "V", "w": "W"}


def wires_faceon(ax, xlim, zlim, delta=sbnd.DELTA_SBND):
    """Face-on view of the anode (firep x across W, z along W), with the
    lattice registration delta (V offset; U-V crossings delta from a Y wire)."""
    offs = {"u": 0.0, "v": delta, "w": 0.0}
    for name, ang, lw in (("u", -60.0, 0.6), ("v", 60.0, 0.6), ("w", 0.0, 1.2)):
        a = math.radians(ang)
        nvec = np.array([math.cos(a), -math.sin(a)])
        dvec = np.array([math.sin(a), math.cos(a)])
        for k in range(-30, 31):
            c = (k * P + offs[name]) * nvec
            s = np.linspace(-40, 40, 2)
            pts = c[None, :] + s[:, None] * dvec[None, :]
            ax.plot(pts[:, 0], pts[:, 1], color=WIRE[name], lw=lw, alpha=0.85 if name == "w" else 0.6)
    ax.set_xlim(*xlim)
    ax.set_ylim(*zlim)
    ax.set_aspect("equal")
    ax.grid(False)


def fig_geometry(fig):
    fg, ax = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw=dict(width_ratios=[1.05, 1]))
    a0 = ax[0]
    wires_faceon(a0, (-7.5, 10.5), (-4.0, 9.0))
    # isochronous track perpendicular to the Y wires, at height z_t
    zt = 1.2
    a0.annotate("", (10.3, zt), (-7.3, zt), arrowprops=dict(arrowstyle="->", color=INK, lw=2.2))
    a0.text(6.3, zt + 0.35, "track\n(isochronous)", color=INK, fontsize=7, va="bottom")
    # crossing period along Y wire 0
    a0.annotate("", (0.0, PER), (0.0, 0.0), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
    a0.text(-0.3, 0.5 * PER, "$P$", color=INK, fontsize=8, ha="right", va="center")
    for j in range(8):
        zz = (j + 0.5) / 8 * PER
        a0.plot([-0.5, 0.5], [zz, zz], color=SERIES[1], lw=1.0)
    a0.text(0.7, PER + 0.15, "slice heights", color=SERIES[1], fontsize=6.5)
    for n in ("u", "v", "w"):
        pass
    a0.text(-7.2, -3.6, "W (collection, vertical; SBND: Y)", color=WIRE["w"], fontsize=7)
    a0.text(-7.2, 8.2, "U, V at $\\pm60^\\circ$ to vertical", color=INK, fontsize=7)
    a0.set_xlabel("$x$ = SBND $z$ (beam) [mm]")
    a0.set_ylabel("$z$ = SBND $y$ (up) [mm]")
    a0.set_title("(a) face-on: pitch 3 mm, $P$ = 3.46 mm", fontsize=9)
    # side view
    a1 = ax[1]
    for name, y in YP.items():
        for k in range(-3, 4):
            a1.add_patch(Circle((k * P, y), 0.32, color=WIRE[name], zorder=3))
        a1.text(-11.6, y, f"{NAME[name]}  {sbnd.RUNS['nominal'].bias[name]:+.0f} V",
                color=WIRE[name], va="center", fontsize=7)
    a1.axhline(-3.0, color=MESH, lw=2)
    a1.text(-11.6, -3.9, "mesh 0 V (gap assumed)", color=MESH, fontsize=6.5, va="top")
    a1.axhline(20.0, color=MUTED, lw=0.8, ls="--")
    a1.text(-11.6, 20.6, "response plane, 100 mm", color=MUTED, fontsize=6.5)
    a1.text(-11.6, 28.6, "cathode $-$100 kV at 2016 mm", color=INK, fontsize=6.5)
    # drifting cloud: point deposit at L -> Gaussian
    for yy, sx, sy in ((26.5, 0.5, 0.35), (14.0, 1.5, 1.0)):
        a1.add_patch(Ellipse((4.0, yy), 2 * sx, 2 * sy, color=SERIES[0], alpha=0.35, lw=0))
    a1.annotate("", (4.0, 10.0), (4.0, 25.5), arrowprops=dict(arrowstyle="->", color=SERIES[0]))
    a1.text(5.6, 14.0, "$\\sigma_T$ (across)\n$\\sigma_L = v\\,\\sigma_t$ (drift)", color=SERIES[0], fontsize=6.5,
            va="center")
    a1.text(-11.6, 13.0, "(axis broken above 9 mm:\n not to scale)", color=MUTED, fontsize=6)
    a1.set_xlim(-12, 10)
    a1.set_ylim(-6, 30)
    a1.set_xlabel("$x$ [mm]")
    a1.set_ylabel("$y$ (drift) [mm]")
    a1.set_yticks([-3, 0, 3, 6])
    a1.set_aspect("equal")
    a1.grid(False)
    a1.set_title("(b) side view", fontsize=9)
    fg.tight_layout()
    fg.savefig(fig / "geometry.pdf")


def fig_models(fig):
    from firep import crossed as X
    planes, _ = sbnd.planes_and_faces(sbnd.RUNS["nominal"])
    fg, ax = plt.subplots(1, 3, figsize=(7.4, 2.4))
    def cell(a, offs, title):
        for name, y in YP.items():
            for k in range(-1, 3):
                a.add_patch(Circle((k * P + offs[name], y), 0.3, color=WIRE[name], zorder=3))
            a.text(-1.9 * P, y, NAME[name], color=WIRE[name], va="center", fontsize=8)
        a.axhline(-3, color=MESH, lw=1.6)
        a.axvspan(-0.5 * P, 0.5 * P, color=SERIES[0], alpha=0.07, lw=0)
        a.set_xlim(-2.1 * P, 2.6 * P)
        a.set_ylim(-4.5, 8.5)
        a.set_aspect("equal")
        a.grid(False)
        a.set_xlabel("$x$ [mm]")
        a.set_title(title, fontsize=8.5)
    cell(ax[0], {"u": 0, "v": 0, "w": 0}, "(a) aligned 2D")
    zz = 0.25 * PER
    off = X.slice_offsets(planes, "w", 0, zz)
    cell(ax[1], {k: float(v) for k, v in off.items()}, f"(b) phase slice at $z$ = {zz:.2f} mm")
    ax[0].set_ylabel("$y$ [mm]")
    wires_faceon(ax[2], (-4.5, 7.5), (-2.0, 6.0))
    for j in range(8):
        zj = (j + 0.5) / 8 * PER
        ax[2].plot([-0.5 * P, 0.5 * P], [zj, zj], color=SERIES[1], lw=0.7, alpha=0.7)
    ax[2].add_patch(plt.Rectangle((-0.5 * P, 0), P, PER, fill=False, ec=SERIES[2], lw=1.4))
    ax[2].set_xlabel("$x$ [mm]")
    ax[2].set_ylabel("$z$ [mm]")
    ax[2].set_title("(c) full 3D: one cell, $p \\times P$", fontsize=8.5)
    fg.tight_layout()
    fg.savefig(fig / "models.pdf")


def box(ax, xy, w, h, text, color, fs=7):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec="none", alpha=0.18))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def arrow(ax, a, b, color=INK, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=color, lw=0.9,
                                 linestyle=ls))


def fig_chain(fig):
    fg, ax = plt.subplots(figsize=(7.4, 3.25))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    y = 3.3
    steps = [("isochronous\ntrack at $L$", SERIES[0]),
             ("bulk drift\n$\\sigma_t^2 = 2D_Lt_d/v^2$\n$\\sigma_z^2 = 2D_Tt_d$", SERIES[0]),
             ("field response\n(line sum over\nwires, heights)", SERIES[2]),
             ("electronics\n14 mV/fC, 2.2 $\\mu$s", SERIES[2]),
             ("ADC 0.5 $\\mu$s\n(noise: next)", SERIES[2])]
    xs = [0.1, 2.05, 4.0, 5.95, 7.9]
    for (t, c), x in zip(steps, xs):
        box(ax, (x, y - 0.45), 1.75, 0.95, t, c)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        arrow(ax, (x0 + 1.75, y), (x1, y))
    # branches
    box(ax, (7.9, 1.55), 1.75, 0.75, "method 1\nraw width $W$", SERIES[1])
    box(ax, (5.95, 1.55), 1.75, 0.75, "method 2: decon\n(response $R_{SP}$)", SERIES[1])
    box(ax, (4.0, 1.55), 1.75, 0.75, "deconvolved\nwidth $W$", SERIES[1])
    arrow(ax, (8.77, y - 0.45), (8.77, 2.3))
    arrow(ax, (8.6, y - 0.45), (6.83, 2.3))
    arrow(ax, (5.95, 1.92), (5.75, 1.92))
    # DepoFluxSplat branch (Sec. 7): the post-drift depo plus Morse smearing
    box(ax, (0.1, 1.5), 1.75, 0.85, "Morse procedure\npoint charges at 6\nimpacts, sim+SP\n$\\to$ smear_long", SERIES[5],
        fs=6.5)
    box(ax, (2.05, 1.5), 1.75, 0.85, "DepoFluxSplat\n$\\sigma_d \\oplus$ smear_long$\\cdot T$\n$\\int$ over ticks\n$\\to$ splat width $W$",
        SERIES[5], fs=6.5)
    arrow(ax, (2.92, y - 0.45), (2.92, 2.35))
    arrow(ax, (1.85, 1.92), (2.05, 1.92))
    ax.text(0.12, 2.45, "DepoFluxSplat branch (Sec. 7)", fontsize=6.5, color=INK, ha="left")
    box(ax, (0.1, 0.25), 3.6, 0.95, "linear fit  $W^2 = \\sigma_0^2 + (2D_L/v^2)\\,t_d$\n(methods 1, 2; splat)", SERIES[3])
    box(ax, (4.0, 0.25), 5.65, 0.95,
        "method 3: forward function $W_B(\\sigma_d)$ from response model $B$\n"
        "invert each $W \\to \\sigma_d$, fit $\\sigma_d^2 = (2D_L/v^2)\\,t_d\\;[+c]$", SERIES[4])
    arrow(ax, (4.0, 1.75), (3.1, 1.2))
    arrow(ax, (2.6, 1.5), (2.0, 1.2))
    arrow(ax, (3.8, 1.55), (4.6, 1.2), ls="--")
    arrow(ax, (8.77, 1.55), (8.0, 1.2))
    arrow(ax, (4.87, 1.55), (5.6, 1.2))
    ax.text(0.1, 4.4, "simulation (Wire-Cell-like truth: constant $D_L$, $D_T$, $v$ in the bulk)",
            fontsize=7.5, color=INK, va="top")
    fg.savefig(fig / "chain.pdf")


def fig_waveforms(fig, frdir):
    fr = F.load_response(f"{frdir}/nominal-full3d.npz")
    sp = F.load_response("garfield")
    tr = F.Transport()
    fg, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for L, c in ((200.0, SERIES[0]), (1000.0, SERIES[1]), (2000.0, SERIES[2])):
        t, y, ta, aa = F.waveform_ens(fr, L, tr, 88.4)
        ip = int(np.argmax(y))
        ax[0].plot(t - t[ip], y / y.max(), color=c, lw=1.2, label=f"L = {L:.0f} mm")
        ia = int(np.argmax(aa))
        ax[0].plot(ta - t[ip], aa / y.max(), "o", ms=2.5, color=c)
        q = F.deconvolve(aa, sp)
        iq = int(np.argmax(q))
        ax[1].plot(ta - ta[iq], q / q.max(), "o-", ms=2.5, lw=1, color=c, label=f"L = {L:.0f} mm")
    ax[0].set_xlim(-6, 10)
    ax[0].set_xlabel("time from peak [$\\mu$s]")
    ax[0].set_ylabel("normalised")
    ax[0].set_title("(a) raw collection pulse (full 3D)", fontsize=9)
    ax[0].legend(fontsize=7)
    ax[1].set_xlim(-6, 6)
    ax[1].set_xlabel("time from peak [$\\mu$s]")
    ax[1].set_title("(b) deconvolved (Garfield response, Gaus_wide)", fontsize=9)
    ax[1].legend(fontsize=7)
    fg.tight_layout()
    fg.savefig(fig / "waveforms.pdf")


def _interleave(fr, L, tr, sp=None, nph=5):
    """Raw ADC (or, with ``sp``, deconvolved) samples at nph phases
    interleaved, i.e. the waveform sampled every T/nph."""
    ts, ys = [], []
    for ph in np.arange(nph) * sbnd.TICK / nph:
        _, _, ta, aa = F.waveform_ens(fr, L, tr, 88.4, phase=ph)
        ys.append(F.deconvolve(aa, sp) if sp is not None else aa)
        ts.append(ta)
    t, y = np.concatenate(ts), np.concatenate(ys)
    o = np.argsort(t)
    return t[o], y[o]


def _trunc_gauss_fit(t, y, frac=0.1, err_frac=0.01):
    """Gaussian fitted to the contiguous samples above ``frac`` of the
    peak.  chi2 uses a per-sample uncertainty of ``err_frac`` of the peak."""
    from scipy.optimize import curve_fit
    ip = int(np.argmax(y))
    h = frac * y[ip]
    i = ip
    while i > 0 and y[i - 1] > h:
        i -= 1
    j = ip
    while j < len(y) - 1 and y[j + 1] > h:
        j += 1
    sel = slice(i, j + 1)
    g = lambda x, A, m, s: A * np.exp(-0.5 * ((x - m) / s) ** 2)
    p, _ = curve_fit(g, t[sel], y[sel], p0=(y[ip], t[ip], 1.0))
    res = y[sel] - g(t[sel], *p)
    chi2 = float(np.sum((res / (err_frac * y[ip])) ** 2))
    ndf = (j - i + 1) - 3
    return dict(A=p[0], mu=p[1], sigma=abs(p[2]), chi2=chi2, ndf=ndf, lo=t[i], hi=t[j],
                model=lambda x: g(x, *p))


def fig_gaussianity(fig, frdir, L=200.0):
    """Raw and deconvolved pulses at short drift, truncated-Gaussian fits and
    residuals, for Garfield and full-3D responses in sim and SP."""
    gar = F.load_response("garfield")
    f3d = F.load_response(f"{frdir}/nominal-full3d.npz")
    tr = F.Transport()
    cases = [("raw", "Garfield", gar, None, MODEL["garfield"], ("Garfield", "--")),
             ("raw", "full 3D", f3d, None, MODEL["full3d"], ("3D", "--")),
             ("sp", "sim Garfield, SP Garfield", gar, gar, MODEL["garfield"], ("Garfield", "Garfield")),
             ("sp", "sim 3D, SP 3D", f3d, f3d, MODEL["full3d"], ("3D", "3D")),
             ("sp", "sim 3D, SP Garfield", f3d, gar, SERIES[4], ("3D", "Garfield"))]
    fg, ax = plt.subplots(2, 2, figsize=(7.4, 4.8), sharex="col",
                          gridspec_kw=dict(height_ratios=[2, 1.1]))
    rows = []
    for kind, label, frs, frp, c, names in cases:
        t, y = _interleave(frs, L, tr, frp)
        fit = _trunc_gauss_fit(t, y)
        col = 0 if kind == "raw" else 1
        x = t - fit["mu"]
        pk = y.max()
        ax[0, col].plot(x, y / pk, color=c, lw=1.4, label=label)
        ax[0, col].plot(x, fit["model"](t) / pk, color=c, lw=0.9, ls="--")
        ax[1, col].plot(x, 100 * (y - fit["model"](t)) / pk, color=c, lw=1.2)
        for a in ax[:, col]:
            a.axvline(fit["lo"] - fit["mu"], color=c, lw=0.5, ls=":")
            a.axvline(fit["hi"] - fit["mu"], color=c, lw=0.5, ls=":")
        rms = F.width_rms(t, y)
        fwhm = F.width_fwhm(t, y)
        rows.append((kind, names, fit, rms, fwhm))
    for col, title, xl in ((0, f"(a) raw ADC, L = {L:.0f} mm", (-7, 10)),
                           (1, "(b) deconvolved (Gaus_wide)", (-7, 7))):
        ax[0, col].set_title(title, fontsize=9)
        ax[0, col].legend(fontsize=6.5, loc="upper right")
        ax[0, col].set_xlim(*xl)
        ax[1, col].axhline(0, color=MUTED, lw=0.6)
        ax[1, col].set_xlabel("time from fitted mean [$\\mu$s]")
    ax[0, 0].set_ylabel("normalised to peak")
    ax[1, 0].set_ylabel("data $-$ fit [% of peak]")
    fg.tight_layout()
    fg.savefig(fig / "gaussianity.pdf")
    Lt = ["\\begin{tabular}{lllrrrrr}", "\\toprule",
          "pulse & sim & SP & mean [$\\mu$s] & $\\sigma$ [$\\mu$s] & $\\chi^2/\\mathrm{ndf}$ & RMS [$\\mu$s]"
          " & FWHM [$\\mu$s] \\\\", "\\midrule"]
    for kind, (ns, nsp), fit, rms, fwhm in rows:
        Lt.append(f"{'raw' if kind == 'raw' else 'deconvolved'} & {ns} & {nsp} & {fit['mu']:.3f} & {fit['sigma']:.3f} & "
                  f"{fit['chi2']:.0f}/{fit['ndf']} & {rms:.3f} & {fwhm:.3f} \\\\")
    Lt += ["\\bottomrule", "\\end{tabular}"]
    (fig / "tab-gaussianity.tex").write_text("\n".join(Lt) + "\n")
    print("\n".join(Lt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figdir")
    ap.add_argument("--frdir", default="runs/fr")
    a = ap.parse_args()
    fig = Path(a.figdir)
    fig.mkdir(parents=True, exist_ok=True)
    fig_geometry(fig)
    fig_models(fig)
    fig_chain(fig)
    fig_waveforms(fig, a.frdir)
    fig_gaussianity(fig, a.frdir)


if __name__ == "__main__":
    main()
