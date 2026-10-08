#!/usr/bin/env python3
"""Geometry diagrams for the quasi-3D note, and the along-wire charge of a
full 3D weighting solution.

    quasi3d_diagrams.py CONFIG FIGDIR [--device cuda]

Writes FIGDIR/q3d-aligned-domain.pdf (the 2D aligned cell),
q3d-crossed-domain.pdf (crossed planes: one uniform row per plane, each in its
own frame), q3d-full3d-domain.pdf (the full 3D set-up: Bloch supercell, fit
region, start patch; and the induced line charge along U and V wires when one
W wire is at unit potential), and q3d-diag.tex (macros).
"""
import argparse
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
import torch

from firep import config as C, crossed as X, wires3d as W

ANGLES = {"u": -35.707, "v": 35.707}
WIRE = {"g": "#6e6e6e", "u": "#eda100", "v": "#2a78d6", "w": "#eb6834"}
INK = "#333333"
MESH = "#1baf7a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888888"})


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def fig_aligned(cfg, faces, out):
    planes = X.planes_from_config(cfg)
    p = planes[0].pitch
    ylo, yhi = faces[0], faces[1]
    fig, (top, bot) = plt.subplots(2, 1, figsize=(5.2, 7.2), sharex=True,
                                   gridspec_kw=dict(height_ratios=[1, 2.4], hspace=0.06))
    for ax in (top, bot):
        ax.axvspan(-p / 2, p / 2, color="#000000", alpha=0.04, lw=0)
        for x in (-p / 2, p / 2):
            ax.axvline(x, color=INK, ls="--", lw=0.8)
        ax.set_xlim(-1.6 * p, 1.6 * p)
        ax.spines[["top", "right"]].set_visible(False)
    top.set_ylim(90, yhi + 6)
    bot.set_ylim(ylo - 1.5, 17)
    top.spines["bottom"].set_visible(False)
    bot.spines["top"].set_visible(False)
    top.tick_params(bottom=False)
    for ax, y0 in ((top, 90), (bot, 17)):
        ax.plot([-1.6 * p, -1.45 * p], [y0, y0], color=INK, lw=0.8, clip_on=False)
    top.axhline(yhi, color=INK, lw=2.5)
    top.text(1.62 * p, yhi, "cathode\n$-10235.5$ V", va="center", fontsize=7)
    top.axhline(100, color="#8a8a8a", lw=0.8, ls=":")
    top.text(1.62 * p, 100, "response plane\n(electrons start)", va="center", fontsize=7)
    top.annotate("", xy=(0.9 * p, 130), xytext=(0.9 * p, 175),
                 arrowprops=dict(arrowstyle="->", color=INK))
    top.text(0.95 * p, 152, "electron\ndrift", fontsize=7)
    bot.axhline(ylo, color=MESH, lw=2.5)
    bot.text(1.62 * p, ylo, "mesh 0 V", va="center", fontsize=7, color=MESH)
    pots = {"g": "$-665$", "u": "$-370$", "v": "0", "w": "0 / float (bad), +820 (good)"}
    for q in planes:
        for j in (-1, 0, 1):
            bot.add_patch(Circle((j * p, q.y), 0.22, color=WIRE[q.name],
                                 alpha=1.0 if j == 0 else 0.35, zorder=3))
        bot.text(1.62 * p, q.y, f"{q.name.upper()}  {pots[q.name]} V", va="center", fontsize=7,
                 color=WIRE[q.name] if q.name != "g" else INK)
    bot.annotate("", xy=(p / 2, -3.2), xytext=(-p / 2, -3.2),
                 arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
    bot.text(0, -2.9, "one pitch, 4.71 mm: periodic", ha="center", fontsize=7)
    bot.set_xlabel("x across the wires [mm]")
    bot.set_ylabel("y [mm]")
    top.set_ylabel("y [mm]")
    top.set_title("aligned 2D cell (wire markers enlarged)", fontsize=9)
    fig.subplots_adjust(right=0.62, left=0.13, top=0.94, bottom=0.08)
    fig.savefig(out)
    plt.close(fig)


def segments(plane, xlim, zlim):
    n, d = W.unit_vectors(plane.a)
    out = []
    corners = np.array([[x, z] for x in xlim for z in zlim])
    xi = corners @ n
    for j in range(int(np.floor(xi.min() / plane.pitch)) - 1, int(np.ceil(xi.max() / plane.pitch)) + 2):
        base = (j * plane.pitch + plane.offset) * n
        ts = []
        ok = True
        for k, lim in ((0, xlim), (1, zlim)):
            if abs(d[k]) < 1e-12:
                ok = lim[0] <= base[k] <= lim[1]
                continue
            ts.append(sorted(((lim[0] - base[k]) / d[k], (lim[1] - base[k]) / d[k])))
        if not ok:
            continue
        lo, hi = max(t[0] for t in ts), min(t[1] for t in ts)
        if hi > lo:
            a, b = base + lo * d, base + hi * d
            out.append((j, a, b))
    return out


def fig_crossed(cfg, out):
    planes = X.planes_from_config(cfg, angles=ANGLES)
    p = planes[0].pitch
    fig = plt.figure(figsize=(12, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35])
    ax = fig.add_subplot(gs[0])
    xlim, zlim = (-2.2 * p, 2.2 * p), (-2.2 * p, 2.2 * p)
    for q in planes:
        if q.name == "g":
            continue
        for j, a, b in segments(q, xlim, zlim):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=WIRE[q.name], lw=1.4)
    for q, at in ((planes[1], (-1.4 * p, 1.4 * p)), (planes[2], (1.0 * p, 1.4 * p)),
                  (planes[3], (0.5 * p, -1.6 * p))):
        n, d = W.unit_vectors(q.a)
        o = np.array(at)
        for vec, lab in ((n, rf"$\xi_{q.name.upper()}$"), (d, rf"$t_{q.name.upper()}$")):
            ax.annotate("", xy=o + 3.0 * vec, xytext=o,
                        arrowprops=dict(arrowstyle="->", color=INK, lw=1.0))
            ax.text(*(o + 3.4 * vec), lab, fontsize=8, ha="center", va="center")
    ax.set(xlim=xlim, ylim=zlim, aspect="equal", xlabel="x [mm]", ylabel="z along W [mm]",
           title="from the cathode: each plane has its own frame")
    ax.spines[["top", "right"]].set_visible(False)
    hand = [plt.Line2D([], [], color=WIRE[n], lw=1.4) for n in ("u", "v", "w")]
    ax.legend(hand, ["U", "V", "W (G above it, aligned)"], frameon=False,
              fontsize=7, loc="lower left")

    ax3 = fig.add_subplot(gs[1], projection="3d")
    xl, zl = (-2 * p, 2 * p), (-2 * p, 2 * p)
    for q in planes:
        for j, a, b in segments(q, xl, zl):
            ax3.plot([a[0], b[0]], [a[1], b[1]], [q.y, q.y], color=WIRE[q.name], lw=1.6)
        ax3.text(xl[1] + 1, zl[0], q.y, f"{q.name.upper()}: uniform $\\lambda_{q.name.upper()}$",
                 fontsize=7, color=WIRE[q.name] if q.name != "g" else INK)
    ax3.set_box_aspect((xl[1] - xl[0], zl[1] - zl[0], 16), zoom=1.15)
    ax3.view_init(elev=24, azim=-58)
    ax3.set(xlabel="x", ylabel="z", zlabel="y")
    ax3.set_title("crossed planes: one uniform line charge per plane", fontsize=9)
    ax3.grid(False)
    for pane in (ax3.xaxis.pane, ax3.yaxis.pane, ax3.zaxis.pane):
        pane.set_facecolor((1, 1, 1, 0))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def line_charge(model, plane_index, wire, t):
    """lambda / (2 pi eps0) in volts along wire ``wire`` of a plane, at
    positions ``t`` along it, for every right-hand side: the uniform row plus
    each Bloch mode's charge e^{i(q j p + beta t)}.  The dipole columns carry
    no net charge."""
    c = (model.coeff / model.scale[:, None]).cpu().numpy()
    start = sum(model.ncols_plane[:plane_index])
    p = model.planes[plane_index]
    lam = np.repeat(c[start][None, :], len(t), axis=0)
    modes = model.modes[plane_index].cpu().numpy()
    M = len(modes)
    # columns are blocked by type: uniform (3), then Re and Im of the
    # monopoles of all M modes, then of the two dipoles (firep.wires3d)
    for k, (q, b) in enumerate(modes):
        ph = q * wire * p.pitch + b * t
        lam += np.cos(ph)[:, None] * c[start + 3 + k][None, :] \
            + np.sin(ph)[:, None] * c[start + 3 + M + k][None, :]
    return lam


def fig_full3d(cfg, faces, out, device):
    planes = X.planes_from_config(cfg, angles=ANGLES)
    p = planes[0].pitch
    lines = []
    fig = plt.figure(figsize=(11, 4.6))
    # (a) set-up from the cathode
    ax = fig.add_subplot(1, 2, 1)
    xl, zl = (-20 * p, 20 * p), (-90, 90)
    for q in planes:
        if q.name in ("u", "v"):
            for j, a, b in segments(q, xl, zl):
                if j % 4 == 0:
                    ax.plot([a[0], b[0]], [a[1], b[1]], color=WIRE[q.name], lw=0.5, alpha=0.6)
    for m in (-1, 0, 1):
        ax.axvline(16 * p * m, color=WIRE["w"], lw=2.2 if m == 0 else 1.2,
                   ls="-" if m == 0 else "--")
    ax.add_patch(Rectangle((-16 * p, -75), 32 * p, 150, fill=False, ec=INK, lw=1.0, ls=":"))
    ax.add_patch(Rectangle((-18.84, -16), 37.68, 32, color="#2a78d6", alpha=0.25, lw=0))
    ax.text(0.5, 78, "fit region (W sensing): $\\pm16p \\times \\pm75$ mm", ha="center", fontsize=7)
    ax.text(0, -26, "electron start patch", ha="center", fontsize=7, color="#2a78d6")
    ax.text(16 * p + 2, 60, "image\n(16 p)", fontsize=7, color=WIRE["w"])
    ax.text(2, 40, "sensing\nW wire", fontsize=7, color=WIRE["w"])
    ax.set(xlim=xl, ylim=zl, xlabel="x [mm]", ylabel="z along W [mm]",
           title="full 3D: one W wire at 1 V, images every 16 pitches")
    ax.spines[["top", "right"]].set_visible(False)

    # (b) induced line charge along U and V wires: varies along each wire
    torch.set_default_dtype(torch.float64)
    m = W.Wires3D.for_problem(planes, faces, W.Problem("weighting", "w", 16), device=device)
    m.fit(n_per=max(16000, 2 * m.ncols), region=dict(angle=0.0, u=(-16 * p, 16 * p), v=(-75, 75)))
    ax2 = fig.add_subplot(1, 2, 2)
    names = [q.name for q in planes]
    for pl, ls in (("v", "-"), ("u", "--")):
        ip = names.index(pl)
        q = planes[ip]
        n, d = W.unit_vectors(q.a)
        for j in (0,):
            # position along the wire where it crosses x = 0 (the sensing W wire)
            # wire j: xi = j p ; point (x, z) = j p n + t d ; x = 0 -> t = -j p n_x / d_x
            t0 = -j * q.pitch * n[0] / d[0]
            t = t0 + np.linspace(-40, 40, 801)
            lam = line_charge(m, ip, j, t)[:, 0]
            ax2.plot(t - t0, lam, color=WIRE[pl], ls=ls, lw=1.4,
                     label=f"{pl.upper()} wire crossing the sensing wire")
            if j == 0:
                lines.append(macro(f"qgLam{pl.upper()}Peak", f"{lam.min():.3f}"))
                lines.append(macro(f"qgLam{pl.upper()}Far", f"{lam[0]:.4f}"))
    iw = names.index("w")
    lamw = line_charge(m, iw, 0, np.linspace(-40, 40, 801))[:, 0]
    lines.append(macro("qgLamW", f"{lamw.mean():.3f}"))
    lines.append(macro("qgLamWvar", f"{100 * (lamw.max() - lamw.min()) / abs(lamw.mean()):.1f}"))
    ax2.axvline(0, color=WIRE["w"], lw=0.8)
    ax2.axhline(0, color="#cccccc", lw=0.6)
    ax2.set(xlabel="distance along the wire from where it crosses the sensing W wire [mm]",
            ylabel=r"induced $\lambda / 2\pi\varepsilon_0$ [V]",
            title="weighting solution: charge varies along U and V wires")
    ax2.legend(frameon=False, fontsize=7)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)

    # drift: how much does the charge vary along V wires?  (bad APA, V_W = 0)
    dplanes = X.planes_from_config(cfg, angles=ANGLES, potentials={"w": 0.0})
    dm = W.Wires3D.for_problem(dplanes, faces, W.Problem("drift"), device=device)
    dm.fit(n_per=3000, region=dict(angle=0.0, u=(-40, 40), v=(-40, 40)))
    iv = names.index("v")
    lv = np.concatenate([line_charge(dm, iv, j, np.linspace(-30, 30, 601))[:, 0] for j in range(-3, 4)])
    lines.append(macro("qgDriftVvar", f"{100 * lv.std() / abs(lv.mean()):.2f}"))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("figdir")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfg = C.load_with_overrides(a.config, ())
    faces = X.faces_from_config(cfg)
    figs = Path(a.figdir)
    fig_aligned(cfg, faces, figs / "q3d-aligned-domain.pdf")
    fig_crossed(cfg, figs / "q3d-crossed-domain.pdf")
    lines = [f"% generated by {Path(__file__).name}; do not edit"]
    lines += fig_full3d(cfg, faces, figs / "q3d-full3d-domain.pdf", a.device)
    (figs / "q3d-diag.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
