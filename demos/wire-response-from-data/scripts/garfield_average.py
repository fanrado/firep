#!/usr/bin/env python3
"""The MCMC tune against neighbourhood averages of continuous responses.

    garfield_average.py GFDIR FIGDIR OUT.json

Inputs in GFDIR (garfield.smk): ning6.npz (X. Ning's six untuned paths),
dense-vw{0,gf,q3}.npz (aligned 2D, 0.005 mm impacts, at V_W = 0, at
Garfield's floating equilibrium and at full 3D's), slices-vw{0,q3}.npz
(phase slices averaged along W), vfloat.json, repro.json.

Everything is compared in Garfield's time (launch at y = 100 mm, before the
37-sample delay) and scaled by convert-garfield's -n, so one collected
electron is about -1.  "Shaped" is a unit-area 2 us cold-electronics shaper.

Observables:
  path    the tuned W paths (0.4 p, 0.5 p) against box averages, 0.1 p wide,
          of the continuous responses around the same impacts;
  region  the W response averaged over impact (WCT's wire_region_average,
          the impact average a track sees), tuned table against the exact
          average of each continuous response;
  fit     X. Ning's five-parameter tune form (w1..w4, st) fitted to make the
          tuned table's region average match each continuous average, on
          shaped W wires -3..3.  w1, w2 enter linearly; w3, w4, st on a grid.

Writes FIGDIR/gf-landing.pdf, gf-paths.pdf, gf-region.pdf, gf-fit.pdf and
the macros FIGDIR/gf.tex.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import garfield_tools as G

INK = "#333333"
GREY = "#8a8a8a"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREEN = "#1baf7a"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.edgecolor": "#888888"})
DT = 0.1
WIRES = 3                      # W wires -3..3 enter the fit
TWIN = (40.0, 100.0)           # us, Garfield time

S_GRID = np.round(np.arange(0.2, 4.0001, 0.05), 3)
ST_GRID = np.arange(550, 751, 5)       # delayed samples, as convert-garfield -w


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def symmetric(cur_w, o):
    """Average of wire +o and -o: the response to impacts over the whole pitch."""
    n = cur_w.shape[0] // 2
    return 0.5 * (cur_w[n + o] + cur_w[n - o])


def wire_stack(cur_w):
    return np.array([symmetric(cur_w, o) for o in range(-WIRES, WIRES + 1)])


def relerr(a, b):
    return float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b ** 2)))


def region_w(table):
    """Region-averaged W current [21, nt] of a six-path table, x NORM."""
    return G.region_average(table["current"][2], table["impact"]) * G.NORM


def cont_w(table):
    return G.continuous_average(table)[2] * G.NORM


class TuneFit:
    """Region average of the tuned six-path table, linear in w1, w2."""

    def __init__(self, ning, tmask):
        self.ning = ning
        self.t = ning["time"]
        self.tmask = tmask
        imp = ning["impact"]
        edges = np.concatenate(([0.0], 0.5 * (imp[1:] + imp[:-1]), [G.PITCH / 2]))
        self.wk = np.diff(edges) / (G.PITCH / 2)
        cur = ning["current"][2] * G.NORM                   # [21, 6, nt]
        self.k4, self.k5 = 4, 5
        base = sum(self.wk[k] * cur[:, k] for k in range(4))
        self.base = self.prep(base)
        self.paths = {k: cur[:, k] for k in (4, 5)}
        self.cache = {}

    def prep(self, cur_w):
        """Shaped, symmetrised wires -3..3 inside the time window, flattened."""
        return G.shaped(wire_stack(cur_w), DT)[:, self.tmask].ravel()

    def stretched(self, k, s, st):
        key = (k, s, st)
        if key not in self.cache:
            c = G.scaled_current(self.t, self.paths[k], 1.0, s, st - G.DELAY)
            self.cache[key] = self.wk[k] * self.prep(c)
        return self.cache[key]

    def model(self, w1, w2, w3, w4, st):
        return self.base + w1 * self.stretched(4, w3, st) + w2 * self.stretched(5, w4, st)

    def fit(self, target, s3_grid=S_GRID, s4_grid=S_GRID, st_grid=ST_GRID):
        """Least squares over the grid; returns best params and the chi2 table."""
        r = target - self.base
        best = None
        chi = np.full((len(st_grid), len(s3_grid), len(s4_grid)), np.inf)
        for i, st in enumerate(st_grid):
            A = np.array([self.stretched(4, s, st) for s in s3_grid])   # [n3, m]
            B = np.array([self.stretched(5, s, st) for s in s4_grid])   # [n4, m]
            AA = np.einsum("im,im->i", A, A)[:, None]
            BB = np.einsum("jm,jm->j", B, B)[None, :]
            AB = A @ B.T
            Ar = (A @ r)[:, None]
            Br = (B @ r)[None, :]
            det = AA * BB - AB ** 2
            w1 = (BB * Ar - AB * Br) / det
            w2 = (AA * Br - AB * Ar) / det
            res = r @ r - w1 * Ar - w2 * Br
            chi[i] = res
            j = np.unravel_index(np.argmin(res), res.shape)
            if best is None or res[j] < best[0]:
                best = (float(res[j]), float(w1[j]), float(w2[j]), float(s3_grid[j[0]]),
                        float(s4_grid[j[1]]), int(st))
        return best, chi


def main():
    gf, figs, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    figs.mkdir(parents=True, exist_ok=True)
    ning = G.load(gf / "ning6.npz")
    tuned = G.tune(ning)
    vf = json.load(open(gf / "vfloat.json"))
    repro = json.load(open(gf / "repro.json"))
    tabs = {k: G.load(gf / f"{k}.npz") for k in
            ("dense-vw0", "dense-vwgf", "dense-vwq3", "slices-vw0", "slices-vwq3")}
    vq3 = tabs["dense-vwq3"]["params"]["vw"]
    label = {"dense-vw0": r"2D, $V_W = 0$",
             "dense-vwgf": rf"2D, floating ({vf['vfloat']:.1f} V)",
             "dense-vwq3": rf"2D at the 3D float ({vq3:.1f} V)",
             "slices-vw0": r"phase slices, $V_W = 0$",
             "slices-vwq3": rf"phase slices, {vq3:.1f} V"}
    style = {"dense-vw0": dict(color=GREY, ls="--", lw=1.2),
             "dense-vwgf": dict(color=BLUE, ls="-", lw=1.2),
             "dense-vwq3": dict(color=BLUE, ls=":", lw=1.2),
             "slices-vw0": dict(color=GREEN, ls="--", lw=1.2),
             "slices-vwq3": dict(color=ORANGE, ls="-", lw=1.4)}
    t = ning["time"]
    tmask = (t >= TWIN[0]) & (t < TWIN[1])
    lines = [f"% generated by {Path(__file__).name}; do not edit"]
    res = dict()

    # --- reproduction facts -------------------------------------------------
    lines += [macro("gfReproDat", f"{repro['dat_max_rel_diff']:.0g}"),
              macro("gfReproFr", f"{repro['fr_max_rel_diff']:.1g}"),
              macro("gfReproPaths", str(repro["fr_paths"])),
              macro("gfReproTune", f"{repro['tune_max_rel_diff']:.0e}"),
              macro("gfTuneStart", f"{repro['tune_start_us_after_launch']:.1f}"),
              macro("gfNoDiff", f"{repro['nodiffusion_max_rel_diff']:.0g}"),
              macro("gfRowOrder", f"{100 * repro['row_order_max_rel_diff']:.1f}"),
              macro("gfQmin", f"{min(repro['garfield_charge_per_electron']):.3f}"),
              macro("gfQmax", f"{max(repro['garfield_charge_per_electron']):.3f}"),
              macro("gfNormInv", f"{repro['norm_inverse']:.3f}"),
              macro("gfVfloat", f"{vf['vfloat']:.1f}"),
              macro("gfVqthree", f"{vq3:.1f}")]

    # --- landing: net charge on the nearest W and V wires against impact ----
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for ax, j, name in ((axs[0], 1, "V"), (axs[1], 2, "W")):
        for k, tab in tabs.items():
            q = tab["current"][j, 10].sum(-1) * DT * G.NORM
            ax.plot(tab["impact"] / G.PITCH, q, label=label[k], **style[k])
        qn = ning["current"][j, 10].sum(-1) * DT * G.NORM
        ax.plot(ning["impact"] / G.PITCH, qn, "s", color=INK, ms=4, label="X. Ning's six paths")
        ax.set(xlabel="impact [pitch]", title=f"nearest {name} wire")
        ax.axhline(0, color="#cccccc", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("net induced charge [electrons]")
    axs[0].legend(frameon=False, fontsize=7, loc="center left")
    fig.tight_layout()
    fig.savefig(figs / "gf-landing.pdf")
    plt.close(fig)
    for k, tab in tabs.items():
        qw = tab["current"][2, 10].sum(-1) * DT * G.NORM
        qv = tab["current"][1, 10].sum(-1) * DT * G.NORM
        x = tab["impact"] / G.PITCH
        on_w = x[qw < -0.5]
        tag = k.replace("-", "").replace("dense", "D").replace("slices", "S").replace("vw", "")
        tag = {"D0": "DZero", "Dgf": "DFloat", "Dq3": "DThree", "S0": "SZero", "Sq3": "SThree"}[tag]
        if len(on_w):
            lines += [macro(f"gf{tag}WFrom", f"{on_w.min():.3f}"),
                      macro(f"gf{tag}WTo", f"{on_w.max():.3f}")]
        res[f"landing-{k}"] = dict(w_collect=[float(on_w.min()), float(on_w.max())] if len(on_w) else None,
                                   qv_avg=float(np.trapezoid(qv, x) / 0.5),
                                   qw_avg=float(np.trapezoid(qw, x) / 0.5))
        lines.append(macro(f"gf{tag}QV", f"{-res[f'landing-{k}']['qv_avg']:.3f}"))

    # --- paths: tuned 0.4 p and 0.5 p against box averages -------------------
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.4))
    for col, (k, x) in enumerate(((4, 1.884), (5, 2.355))):
        T = tuned["current"][2, 10, k] * G.NORM
        U = ning["current"][2, 10, k] * G.NORM
        for row, f in enumerate((lambda c: c, lambda c: G.shaped(c, DT))):
            ax = axs[row, col]
            ax.plot(t, f(T), color=INK, lw=2.0, label="tuned (MCMC best fit)")
            ax.plot(t, f(U), color=GREY, lw=1.6, label="untuned path")
            for key in ("dense-vwgf", "slices-vwq3"):
                c = G.window_average(tabs[key], x, "box", 0.1 * G.PITCH)[2, 10] * G.NORM
                ax.plot(t, f(c), label=f"box average, {label[key]}", **style[key])
            ax.set_xlim(55, 80)
            ax.axhline(0, color="#cccccc", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"W wire 0, path at {x / G.PITCH:.1f} pitch, " + ("raw" if row == 0 else "2 us shaper"))
            if row == 1:
                ax.set_xlabel(r"time from launch at $y = 100$ mm [$\mu$s]")
        sh = lambda c: G.shaped(c, DT)
        for key in tabs:
            c = G.window_average(tabs[key], x, "box", 0.1 * G.PITCH)[2] * G.NORM
            res[f"path{k}-{key}"] = dict(
                q=float(c[10].sum() * DT), q_tuned=float(T.sum() * DT),
                rel_to_tuned=relerr(sh(wire_stack(c)), sh(wire_stack(tuned["current"][2, :, k] * G.NORM))))
    axs[0, 0].set_ylim(-0.12, 0.12)
    axs[1, 0].set_ylim(-0.06, 0.03)
    axs[0, 0].set_ylabel(r"current [e/$\mu$s]")
    axs[1, 0].set_ylabel(r"current [e/$\mu$s]")
    axs[1, 1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(figs / "gf-paths.pdf")
    plt.close(fig)

    # --- region averages -------------------------------------------------------
    RT, RU = region_w(tuned), region_w(ning)
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.4))
    for row, o in enumerate((0, 1)):
        for col, f in enumerate((lambda c: c, lambda c: G.shaped(c, DT))):
            ax = axs[row, col]
            ax.plot(t, f(symmetric(RT, o)), color=INK, lw=2.0, label="tuned table (MCMC)")
            ax.plot(t, f(symmetric(RU, o)), color=GREY, lw=1.6, label="untuned table")
            for key in tabs:
                ax.plot(t, f(symmetric(cont_w(tabs[key]), o)), label=label[key], **style[key])
            ax.set_xlim(55, 80)
            ax.axhline(0, color="#cccccc", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"W wire {o}{' (and -1)' if o else ''}, impact average, "
                         + ("raw" if col == 0 else "2 us shaper"))
            if row == 1:
                ax.set_xlabel(r"time from launch at $y = 100$ mm [$\mu$s]")
    axs[0, 0].set_ylim(-0.45, 0.12)
    axs[0, 1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(figs / "gf-region.pdf")
    plt.close(fig)
    sh = lambda c: G.shaped(wire_stack(c), DT)[:, tmask]
    for key in tabs:
        res[f"region-{key}"] = dict(rel_tuned=relerr(sh(cont_w(tabs[key])), sh(RT)),
                                    rel_untuned=relerr(sh(cont_w(tabs[key])), sh(RU)))
    res["region-untuned"] = dict(rel_tuned=relerr(sh(RU), sh(RT)))
    for key, tag in (("dense-vw0", "DZero"), ("dense-vwgf", "DFloat"), ("dense-vwq3", "DThree"),
                     ("slices-vw0", "SZero"), ("slices-vwq3", "SThree")):
        lines.append(macro(f"gfRegion{tag}", f"{100 * res[f'region-{key}']['rel_tuned']:.0f}"))
        lines.append(macro(f"gfRegionU{tag}", f"{100 * res[f'region-{key}']['rel_untuned']:.0f}"))
    lines.append(macro("gfRegionUntuned", f"{100 * res['region-untuned']['rel_tuned']:.0f}"))

    # --- fit the tune form to each continuous average -------------------------
    tf = TuneFit(ning, tmask)
    tgt_tuned = tf.prep(RT)
    fits = {}
    best, _ = tf.fit(tgt_tuned)
    fits["tuned"] = best                                       # closure check
    for key in tabs:
        best, chi = tf.fit(tf.prep(cont_w(tabs[key])))
        fits[key] = best
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.6))
    axs = axs.ravel()
    profiles = {}
    for key in tabs:
        _, chi = tf.fit(tf.prep(cont_w(tabs[key])))
        norm = np.sum(tf.prep(cont_w(tabs[key])) ** 2)
        profiles[key] = (np.sqrt(chi.min(axis=(0, 1)) / norm), np.sqrt(chi.min(axis=(1, 2)) / norm))
    for key in ("dense-vwgf", "slices-vwq3"):
        chi2, w1, w2, w3, w4, st = fits[key]
        m = tf.model(w1, w2, w3, w4, st).reshape(2 * WIRES + 1, -1)
        tg = tf.prep(cont_w(tabs[key])).reshape(2 * WIRES + 1, -1)
        for ax, o in zip(axs[:2], (0, 1)):
            ax.plot(t[tmask], tg[WIRES + o], lw=2.4, alpha=0.5, label=f"target: {label[key]}", **{
                k: v for k, v in style[key].items() if k != "lw"})
            ax.plot(t[tmask], m[WIRES + o], color=style[key]["color"], lw=0.9, ls="-",
                    label=f"tune form fitted: ({w1:.2f}, {w2:.2f}, {w3:.2f}, {w4:.2f}, {st})")
    mc = tf.model(*G.TUNE_BEST).reshape(2 * WIRES + 1, -1)
    for ax, o in zip(axs[:2], (0, 1)):
        ax.plot(t[tmask], mc[WIRES + o], color=INK, lw=1.4, label="MCMC best fit")
        ax.set(xlim=(55, 80), xlabel=r"time [$\mu$s]", title=f"W wire {o}: impact average, shaped")
        ax.axhline(0, color="#cccccc", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(frameon=False, fontsize=6, loc="lower right")
    # parameter comparison
    ax = axs[2]
    names = ["w1", "w2", "w3", "w4", "st/250"]
    xs = np.arange(5)
    ax.plot(xs, list(G.TUNE_BEST[:4]) + [G.TUNE_BEST[4] / 250], "s", color=INK, ms=7, label="MCMC")
    for key, mk in (("dense-vwgf", "o"), ("dense-vwq3", "^"), ("slices-vwq3", "D"), ("dense-vw0", "x")):
        b = fits[key]
        ax.plot(xs + 0.12, list(b[1:5]) + [b[5] / 250], mk, color=style[key]["color"], ms=5,
                label=label[key])
    ax.set_xticks(xs, names)
    ax.axhline(0, color="#cccccc", lw=0.6)
    ax.set_title("tune parameters")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=6)
    ax = axs[3]
    for key in ("dense-vw0", "dense-vwgf", "dense-vwq3", "slices-vwq3", "slices-vw0"):
        ax.plot(S_GRID, profiles[key][0], label=label[key], **style[key])
    ax.axvline(G.TUNE_BEST[3], color=INK, lw=0.8, ls=":")
    ax.text(G.TUNE_BEST[3], ax.get_ylim()[1], " MCMC", fontsize=7, va="top")
    ax.set(xlabel="$w_4$ (tail stretch of the 0.5-pitch path)",
           ylabel="relative residual, others free", title="profile in $w_4$")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs / "gf-fit.pdf")
    plt.close(fig)

    tags = {"tuned": "Closure", "dense-vw0": "DZero", "dense-vwgf": "DFloat",
            "dense-vwq3": "DThree", "slices-vw0": "SZero", "slices-vwq3": "SThree"}
    for key, b in fits.items():
        chi2, w1, w2, w3, w4, st = b
        tgt = tgt_tuned if key == "tuned" else tf.prep(cont_w(tabs[key]))
        relfit = float(np.sqrt(chi2 / np.sum(tgt ** 2)))
        mc_rel = relerr(tf.model(*G.TUNE_BEST), tgt)
        res[f"fit-{key}"] = dict(w1=w1, w2=w2, w3=w3, w4=w4, st=st, rel=relfit, mcmc_rel=mc_rel)
        tg = tags[key]
        lines += [macro(f"gfFit{tg}Wa", f"{w1:+.2f}"), macro(f"gfFit{tg}Wb", f"{w2:.2f}"),
                  macro(f"gfFit{tg}Wc", f"{w3:.2f}"), macro(f"gfFit{tg}Wd", f"{w4:.2f}"),
                  macro(f"gfFit{tg}St", f"{st}"), macro(f"gfFit{tg}Rel", f"{100 * relfit:.0f}"),
                  macro(f"gfFit{tg}Mcmc", f"{100 * mc_rel:.0f}")]

    json.dump(res, open(out, "w"), indent=1)
    (figs / "gf.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
