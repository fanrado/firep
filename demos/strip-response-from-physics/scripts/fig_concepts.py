#!/usr/bin/env python3
"""Geometry and concept figures for the strip note.

    fig_concepts.py FIGDIR [--solution runs/sol/nofr4-drift.npz]

Writes FIGDIR/stack.pdf (the readout plane in cross-section), layers.pdf
(each copper layer over the drift supercell), models.pdf (the four models),
density.pdf (the fitted surface charge of a layer, with its edge
singularity) and concepts.tex (macros).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdvd as P  # noqa: E402
from style import plt, WIRE, INK, MUTED, MESH, SERIES, macro, nominor  # noqa: E402

COL = {"shield": "#6e6e6e", "u": WIRE["u"], "v": WIRE["v"], "w": WIRE["w"]}
FR4 = "#d9c27a"


def fig_stack(out):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.linspace(0, 6 * P.D, 3001)
    for b0, b1 in P.BOARDS:
        ax.add_patch(Rectangle((0, b0), 6 * P.D, b1 - b0, color=FR4, alpha=0.5, lw=0))
    # a cut at z = 0 through the real holes
    hole = P.open_sdf("nofr4")(x, np.zeros_like(x)) < 0
    for b0, b1 in P.BOARDS:
        for i0, i1 in runs(hole):
            ax.add_patch(Rectangle((x[i0], b0), x[i1] - x[i0], b1 - b0, color="white", lw=0))
    for p in P.PLANES:
        cu = P.sdf_full(p)(x, np.zeros_like(x)) < 0
        for i0, i1 in runs(cu):
            ax.plot([x[i0], x[i1]], [p.y, p.y], color=COL[p.name], lw=3, solid_capstyle="butt")
        ax.text(6 * P.D + 0.3, p.y, f"{p.name.upper() if p.name != 'shield' else 'shield'}  {p.potential:+.0f} V",
                color=COL[p.name], va="center", fontsize=8)
    ax.axhline(P.Y_LO, color=MESH, lw=2)
    ax.text(6 * P.D + 0.3, P.Y_LO, "ground  0 V", color=MESH, va="center", fontsize=8)
    ax.text(0.2, 1.6, "FR4", color=INK, fontsize=7, va="center")
    ax.text(0.2, 14.8, "FR4", color=INK, fontsize=7, va="center")
    ax.annotate("", (3, 22), (3, 18.5), arrowprops=dict(arrowstyle="->", color=INK))
    ax.text(3.3, 20.5, f"to the cathode ({P.Y_HI:.0f} mm, {P.V_CATHODE:.0f} V)", fontsize=7, color=INK)
    ax.set_xlim(0, 6 * P.D)
    ax.set_ylim(P.Y_LO - 1, 23)
    ax.set_xlabel("$x$ (across W) [mm]")
    ax.set_ylabel("$y$ [mm]")
    ax.set_title("cross-section at $z = 0$ (one drift cell; holes cut through their centres)",
                 fontsize=8.5, color=INK)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out / "stack.pdf")


def runs(mask):
    """Index ranges of consecutive True values."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def fig_layers(out):
    e1, e2 = P.cell_vectors("nofr4", "drift")
    Lx, Lz = e1[0], e2[1]
    xs = np.linspace(-0.25 * Lx, 1.25 * Lx, 700)
    zs = np.linspace(-0.25 * Lz, 1.25 * Lz, 420)
    X, Z = np.meshgrid(xs, zs, indexing="xy")
    fig, axs2 = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True, sharey=True)
    axs = axs2.flat
    for ax, p in zip(axs, P.PLANES):
        cu = P.sdf_full(p)(X, Z) < 0
        img = np.zeros(X.shape + (4,))
        rgb = np.array(plt.matplotlib.colors.to_rgb(COL[p.name]))
        img[cu, :3] = rgb
        img[cu, 3] = 0.85
        ax.imshow(img, origin="lower", extent=(xs[0], xs[-1], zs[0], zs[-1]), interpolation="nearest")
        ax.add_patch(Rectangle((0, 0), Lx, Lz, fill=False, ec=INK, lw=1.0, ls="--"))
        ax.set_title(f"{p.name if p.name == 'shield' else p.name.upper()} ($y$ = {p.y} mm)", fontsize=8.5, color=INK)
        ax.set_aspect("equal")
        ax.grid(False)
    for ax in axs2[1]:
        ax.set_xlabel("$x$ [mm]")
    for ax in axs2[:, 0]:
        ax.set_ylabel("$z$ (along W) [mm]")
    fig.tight_layout()
    fig.savefig(out / "layers.pdf")


def fig_models(out, z0=3.0):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0))
    x = np.linspace(0, 6 * P.D, 3061)

    def section(ax, model, title, fr4=False, z=0.0):
        for b0, b1 in P.BOARDS:
            if fr4:
                ax.add_patch(Rectangle((0, b0), 6 * P.D, b1 - b0, color=FR4, alpha=0.5, lw=0))
            op = P.open_sdf(model, z)(x, np.full_like(x, z)) < 0
            for i0, i1 in runs(op):
                ax.add_patch(Rectangle((x[i0], b0), x[i1] - x[i0], b1 - b0, color="white" if fr4 else "#eef3fa",
                                       lw=0, zorder=1))
            if not fr4:
                for i0, i1 in runs(~op):
                    ax.add_patch(Rectangle((x[i0], b0), x[i1] - x[i0], b1 - b0, fill=False, hatch="////",
                                           ec="#c8c8c8", lw=0, zorder=1))
        for p in P.PLANES:
            cu = P.layer_sdf(p, model, z)(x, np.full_like(x, z)) < 0
            for i0, i1 in runs(cu):
                ax.plot([x[i0], x[i1]], [p.y, p.y], color=COL[p.name], lw=3, solid_capstyle="butt", zorder=3)
        ax.set_xlim(0, 6 * P.D)
        ax.set_ylim(-2, 18.5)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xlabel("$x$ [mm]")
        ax.set_ylabel("$y$ [mm]")
        ax.grid(False)

    section(axs[0, 0], "slots", "(a) 2D aligned: holes as slots, all strips parallel")
    section(axs[0, 1], "slice", f"(b) 2D phase slice at $z$ = {z0} mm", z=z0)
    section(axs[1, 0], "nofr4", "(c) 3D, uniform permittivity (cut at $z$ = 0)")
    section(axs[1, 1], "fr4", "(d) 3D with FR4 boards (cut at $z$ = 0)", fr4=True)
    fig.tight_layout()
    fig.savefig(out / "models.pdf")


def fig_density(out, solution):
    import torch
    import solve as SV
    st, meta = SV.load(solution, "cuda:0")
    li = [L.name for L in st.layers].index("w")
    sig = st.density(st.u[li], li).cpu().numpy()
    x, z = st.x, st.z
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.6, 1]))
    m = np.ma.masked_equal(sig, 0.0)
    lim = np.percentile(np.abs(m.compressed()), 99)
    im = axs[0].pcolormesh(x, z, m, cmap="Oranges", vmin=0, vmax=lim, shading="auto")
    axs[0].set_aspect("equal")
    axs[0].set_xlabel("$x$ [mm]")
    axs[0].set_ylabel("$z$ [mm]")
    axs[0].set_title("W surface charge (drift; clipped at the 99th percentile)", fontsize=8.5, color=INK)
    plt.colorbar(im, ax=axs[0], label="$\\sigma/\\varepsilon_0$ [V/mm]")
    axs[0].grid(False)
    # a cut across a strip edge: sigma against distance from the edge
    sd = st.layers[li].sdf(x, z)
    d = -sd[sd < 0]
    s = sig[sd < 0]
    bins = np.geomspace(st.h / 2, 1.0, 25)
    mid, med = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (d >= lo) & (d < hi)
        if k.sum() > 20:
            mid.append(np.sqrt(lo * hi)), med.append(np.median(s[k]))
    axs[1].loglog(mid, med, "o-", color=SERIES[1], ms=3, label="fit (median over the layer)")
    ref = np.array(mid)
    axs[1].loglog(ref, med[3] * np.sqrt(ref[3] / ref), ":", color=INK, label="$\\propto d^{-1/2}$")
    nominor(axs[1])
    axs[1].set_xlabel("distance from the nearest edge or rim $d$ [mm]")
    axs[1].set_ylabel("$\\sigma/\\varepsilon_0$ [V/mm]")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "density.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figdir")
    ap.add_argument("--solution", default=None)
    a = ap.parse_args()
    out = Path(a.figdir)
    out.mkdir(parents=True, exist_ok=True)
    fig_stack(out)
    fig_layers(out)
    fig_models(out)
    if a.solution:
        fig_density(out, a.solution)
    lines = [macro("cD", f"{P.D:.2f}"), macro("cA", f"{P.A:.3f}"), macro("cR", f"{P.R_HOLE:.2f}"),
             macro("cOpen", f"{100 * P.OPEN:.1f}"), macro("cSlot", f"{P.OPEN * P.D:.3f}"),
             macro("cVcath", f"{P.V_CATHODE:.0f}"), macro("cPeriodAlong", f"{3 * P.A:.2f}"),
             macro("cCellX", f"{6 * P.D:.1f}"), macro("cCellZ", f"{3 * P.A:.2f}"),
             macro("cWebbing", f"{P.A - 2 * P.R_HOLE:.2f}")]
    (out / "concepts.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
