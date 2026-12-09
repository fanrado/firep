"""Figures for every stage of a Morse case, and for scans.

``case_pdf`` writes one multi-page PDF per case (four pages per plane):

1. response and path sampling: the truth table on the central and next
   electrode against impact and time, with the paths the simulation keeps;
   the SP's wire-region-averaged response against the exact average; the
   path weights of each.
2. forward convolution: every Morse track's ADC frame, and waveforms.
3. signal processing: the filters, the overall response spectrum, every
   track's deconvolved frame.
4. fit and average: the channel-summed total with Wire-Cell's mask and fit,
   every track's channel profile and fit, sigma against impact.

``scan_summary`` draws the Morse numbers of many cases side by side.
"""

from __future__ import annotations

import math

import numpy as np

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
PLANE_COLOR = {"u": SERIES[0], "v": SERIES[1], "w": SERIES[2]}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 8.5, "axes.titlesize": 9, "legend.frameon": False,
        "lines.linewidth": 1.4, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "savefig.facecolor": "#fcfcfb",
    })
    div = LinearSegmentedColormap.from_list("bgr", ["#104281", "#2a78d6", "#f0efec", "#e34948", "#a32a2a"])
    seq = LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#cde2fb", "#6da7ec", "#2a78d6", "#104281", "#0d366b"])
    return plt, div, seq


def _window(cur, tick, frac=2e-3, pad=2.0):
    mag = np.abs(cur).max(axis=tuple(range(cur.ndim - 1)))
    live = np.flatnonzero(mag > frac * mag.max())
    return max(live[0] * tick - pad, 0.0), live[-1] * tick + pad


def _sym(a):
    v = float(np.nanmax(np.abs(a))) or 1.0
    return -v, v


# --------------------------------------------------------------------------
# page 1: response and sampling
# --------------------------------------------------------------------------


def page_response(plt, div, seq, k, title):
    tab, sim, sps = k["truth"], k["sim"], k["sps"]
    from .tables import exact_region_average
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    t0, t1 = _window(tab.current[tab.row(0)], tab.tick)
    xs = tab.xs / tab.pitch
    for a, o in zip(ax[0], (0, 1)):
        c = tab.current[tab.row(o)]
        lo, hi = _sym(c)
        im = a.imshow(c, aspect="auto", origin="lower", cmap=div, vmin=lo, vmax=hi,
                      extent=(0, tab.nt * tab.tick, xs[0] - 0.5 / tab.N, xs[-1] + 0.5 / tab.N))
        a.set_xlim(t0, t1)
        a.set_xlabel("time from response plane [us]")
        a.set_ylabel("impact [pitch]")
        a.set_title(f"truth current on electrode {o:+d}; lines: sim paths")
        a.grid(False)
        for xm in sim.xm / tab.pitch:
            a.axhline(xm, color=INK, lw=0.5, alpha=0.6)
        fig.colorbar(im, ax=a, label="e/us per electron")
    # region averages
    a = ax[1, 0]
    ex = exact_region_average(tab)
    ra = sps.region_average()
    for i, o in enumerate(range(-2, 3)):
        if not sps.table.has(o):
            continue
        col = SERIES[i]
        a.plot(sps.table.time, ra[sps.table.row(o)], color=col, label=f"offset {o:+d}")
        if tab.has(o) and tab.tick == sps.table.tick:
            a.plot(tab.time, ex[tab.row(o)], color=col, ls=":", lw=1.0)
    a.set_xlim(t0, t1)
    a.set_xlabel("time [us]")
    a.set_ylabel("e/us per electron")
    a.set_title(f"SP response [{sps.scheme.name}] (solid) vs exact average (dotted)")
    a.legend(ncol=1, loc="upper right", fontsize=7)
    # weights
    a = ax[1, 1]
    for i, (s, lab) in enumerate(((sim, "simulation paths"), (sps, "SP region weights"))):
        w = s.region_weights() if i == 1 else np.full(len(s.xm), 1.0 / len(s.xm))
        a.bar(s.xm / s.table.pitch + (i - 0.5) * 0.012, w, width=0.012, color=SERIES[i], label=lab)
    a.set_xlabel("path position in cell [pitch]")
    a.set_ylabel("weight")
    a.set_title(f"path positions: sim [{sim.scheme.name}], SP weights [{sps.scheme.name}]")
    a.legend()
    fig.suptitle(title + "\n1. response and path sampling", color=INK)
    return fig


# --------------------------------------------------------------------------
# page 2: forward
# --------------------------------------------------------------------------


def _frame_grid(plt, cmap, arrays, wires, t, impacts, title, label, window):
    n = len(arrays)
    nc = min(n, 6)
    nr = int(math.ceil(n / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(2.0 * nc + 1, 2.6 * nr + 0.6), squeeze=False,
                           constrained_layout=True, sharey=True)
    lo, hi = _sym(np.array(arrays))
    for i, (a, arr) in enumerate(zip(ax.flat, arrays)):
        im = a.imshow(arr, aspect="auto", origin="lower", cmap=cmap, vmin=lo, vmax=hi,
                      extent=(t[0], t[-1], wires[0] - 0.5, wires[-1] + 0.5))
        a.set_xlim(*window)
        a.set_ylim(-6.5, 6.5)
        a.grid(False)
        a.set_title(f"impact {impacts[i]:.2f} p")
        a.set_xlabel("time [us]")
        if i % nc == 0:
            a.set_ylabel("electrode")
    for a in list(ax.flat)[n:]:
        a.axis("off")
    fig.colorbar(im, ax=ax, label=label, shrink=0.8)
    fig.suptitle(title, color=INK)
    return fig


def page_forward(plt, div, seq, k, title):
    frs, pat = k["frames"], k["pattern"]
    fr = frs[0]
    t0, t1 = _window(np.array([f.adc for f in frs]), fr.tick, pad=4.0)
    t0 += fr.t[0]
    t1 += fr.t[0]
    figs = [_frame_grid(plt, div, [f.adc / pat.charge for f in frs], fr.wires, fr.t, pat.impacts,
                        title + "\n2a. forward: ADC frames per Morse track", "ADC per electron", (t0, t1))]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True, sharey=True)
    for a, w in zip(ax, (-1, 0, 1)):
        iw = int(np.flatnonzero(fr.wires == w)[0])
        for i, f in enumerate(frs):
            col = SERIES[i % len(SERIES)] if len(frs) <= 8 else None
            a.plot(f.t, f.adc[iw] / pat.charge * 1e3, color=col, label=f"{pat.impacts[i]:.2f} p")
        a.set_xlim(t0, t1)
        a.set_title(f"electrode {w:+d}")
        a.set_xlabel("time [us]")
    ax[0].set_ylabel("ADC per 1000 electrons")
    if len(frs) <= 8:
        ax[-1].legend(title="impact")
    fig.suptitle(title + f"\n2b. ADC waveforms ({fr.meta.get('time_mode')} time, sim [{fr.meta.get('scheme')}])",
                 color=INK)
    figs.append(fig)
    return figs


# --------------------------------------------------------------------------
# page 3: SP
# --------------------------------------------------------------------------


def page_sp(plt, div, seq, k, title):
    proc, frs, sig, pat = k["proc"], k["frames"], k["signals"], k["pattern"]
    fr = frs[0]
    _, spec = proc.deconvolve(fr, keep=True)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    ft = np.fft.fftshift(spec["ft"])
    ax[0].plot(ft, np.fft.fftshift(spec["Ft"]), color=SERIES[0])
    ax[0].set_xlim(0, ft.max())
    ax[0].set_xlabel("frequency [MHz]")
    ax[0].set_title(f"time filter (Gaus_wide sigma {proc.filters.time.sigma:.3f} MHz)")
    fw = np.fft.fftshift(spec["fw"])
    wf = proc.filters.wire(proc.plane, proc.collection)
    ax[1].plot(fw, np.fft.fftshift(spec["Fw"]), color=SERIES[1], marker="o", ms=3)
    ax[1].set_xlim(0, 0.5)
    ax[1].set_xlabel("wire frequency [cycles / wire]")
    ax[1].set_title(f"wire filter (sigma {wf.sigma * math.sqrt(math.pi):.2f}/sqrt(pi), "
                    f"{1 / (math.pi * wf.sigma):.2f} wires)")
    R = np.abs(np.fft.fftshift(spec["R"], axes=0))
    nt = R.shape[1] // 2
    im = ax[2].imshow(np.log10(R[:, :nt] + 1e-12 * R.max()), aspect="auto", origin="lower", cmap=seq,
                      extent=(0, spec["ft"][nt - 1], fw[0], fw[-1]))
    ax[2].grid(False)
    ax[2].set_xlabel("frequency [MHz]")
    ax[2].set_ylabel("wire frequency")
    ax[2].set_title("|overall response|, log10 [ADC / e]")
    fig.colorbar(im, ax=ax[2])
    fig.suptitle(title + f"\n3a. signal processing [{proc.label}]", color=INK)
    t0 = pat.t0 - 8
    t1 = pat.t0 + 8
    f2 = _frame_grid(plt, div, sig, fr.wires, fr.t, pat.impacts,
                     title + "\n3b. deconvolved charge per Morse track", "electrons per tick per electron",
                     (t0, t1))
    return [fig, f2]


# --------------------------------------------------------------------------
# page 4: fit
# --------------------------------------------------------------------------


def page_fit(plt, div, seq, k, title, result=None):
    ms, sig, pat = k["summary"], k["signals"], k["pattern"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.2), constrained_layout=True)
    w = np.asarray(ms.weights)
    total = sum(wi * s.sum(axis=0) for wi, s in zip(w, sig))
    x = np.arange(total.size)
    tp = ms.total
    a = ax[0, 0]
    a.axvspan(tp.mask[0] - 0.5, tp.mask[1] - 0.5, color=GRID, alpha=0.7, lw=0, label="fit mask")
    a.plot(x, total, color=INK, marker="o", ms=3, lw=0.8, label="sum over tracks and channels")
    xf = np.linspace(tp.mask[0] - 3, tp.mask[1] + 3, 400)
    a.plot(xf, tp.model(xf), color=SERIES[1], label=f"Gaussian fit, sigma {tp.sigma:.3f} ticks")
    a.set_xlim(tp.peak - 15, tp.peak + 15)
    a.set_xlabel("tick")
    a.set_ylabel("charge per tick")
    a.set_title("smear_long: wave_peaks on channel-summed total")
    a.legend()
    a = ax[0, 1]
    for i, (s, c) in enumerate(zip(sig, ms.chan)):
        col = SERIES[i % len(SERIES)]
        prof = s[:, tp.peak]
        wires = np.arange(prof.size)
        a.plot(wires, prof, color=col, marker="o", ms=3, lw=0, label=f"{pat.impacts[i]:.2f} p")
        if c.sigma:
            xf = np.linspace(c.peak - 4, c.peak + 4, 200)
            a.plot(xf, c.model(xf), color=col, lw=1.0)
    mid = sig[0].shape[0] // 2
    a.set_xlim(mid - 5, mid + 5)
    a.set_xlabel("channel index")
    a.set_ylabel("charge at peak tick")
    a.set_title("smear_tran: channel profile at peak tick, per track")
    if len(sig) <= 8:
        a.legend(title="impact", ncol=2)
    a = ax[1, 0]
    imp = np.asarray(pat.impacts)
    a.plot(imp, [t.sigma or np.nan for t in ms.tick], color=SERIES[0], marker="o", label="Gaussian fit")
    a.plot(imp, ms.extra["binned_long_tracks"], color=SERIES[1], marker="s", label="binned-Gaussian fit")
    a.axhline(ms.smear_long, color=INK2, ls="--", lw=1, label=f"smear_long {ms.smear_long:.3f}")
    a.set_xlabel("impact [pitch]")
    a.set_ylabel("sigma [ticks]")
    a.set_title("longitudinal sigma per track")
    a.legend()
    a = ax[1, 1]
    a.plot(imp, [c.sigma or np.nan for c in ms.chan], color=SERIES[0], marker="o", label="Gaussian fit (Morse)")
    a.plot(imp, [v if v is not None else np.nan for v in ms.extra["binned_tran"]], color=SERIES[1], marker="s",
           label="binned-Gaussian fit")
    a.axhline(ms.smear_tran, color=INK2, ls="--", lw=1, label=f"smear_tran {ms.smear_tran:.3f}")
    a.set_xlabel("impact [pitch]")
    a.set_ylabel("sigma [wires]")
    a.set_title("transverse sigma per track")
    a.legend()
    sub = ""
    if result is not None:
        sub = (f": mean over {len(result.runs)} (along, phase): smear_long {result.smear_long:.3f} "
               f"± {result.smear_long_std:.3f} ticks, smear_tran {result.smear_tran:.3f} ± {result.smear_tran_std:.3f}")
    fig.suptitle(title + "\n4. fit and average" + sub, color=INK)
    return fig


def case_figures(res):
    plt, div, seq = _mpl()
    figs = []
    for pr in res.planes:
        k = pr.keep
        if not k:
            continue
        title = f"{res.case.label()} — plane {pr.plane}"
        figs.append(page_response(plt, div, seq, k, title))
        figs += page_forward(plt, div, seq, k, title)
        figs += page_sp(plt, div, seq, k, title)
        figs.append(page_fit(plt, div, seq, k, title, pr))
    return figs


def case_pdf(res, path):
    plt, _, _ = _mpl()
    from matplotlib.backends.backend_pdf import PdfPages
    figs = case_figures(res)
    with PdfPages(path) as pdf:
        for f in figs:
            pdf.savefig(f)
            plt.close(f)


# --------------------------------------------------------------------------
# scans
# --------------------------------------------------------------------------


def scan_summary(rows: list[dict], path, key_label=lambda r: r["label"], title="Morse extra smearing"):
    """Dot plots of smear_long and smear_tran per case and plane (two
    panels, one quantity each)."""
    plt, _, _ = _mpl()
    labels = [key_label(r) for r in rows]
    n = len(rows)
    fig, ax = plt.subplots(1, 2, figsize=(12, 0.32 * n + 1.6), constrained_layout=True, sharey=True)
    y = np.arange(n)[::-1]
    for a, q, unit in ((ax[0], "smear_long", "ticks"), (ax[1], "smear_tran", "pitches")):
        for j, pl in enumerate("uvw"):
            vals = []
            errs = []
            for r in rows:
                p = next((p for p in r["planes"] if p["plane"] == pl), None)
                vals.append(p[q] if p else np.nan)
                errs.append(p[q + "_std"] if p else 0.0)
            a.errorbar(vals, y + (1 - j) * 0.22, xerr=errs, fmt="o", ms=4.5, color=PLANE_COLOR[pl],
                       mec="#fcfcfb", mew=1, elinewidth=1, label=pl.upper())
        a.set_xlabel(f"{q} [{unit}]")
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(labels, fontsize=7)
    ax[1].legend(title="plane", loc="lower right")
    fig.suptitle(title, color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)
