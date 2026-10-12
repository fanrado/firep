#!/usr/bin/env python3
"""Concept figures: the four geometry models, the basis functions of B_c,
and one training batch of the sampling scheme.

    fig_concepts.py DRIFT_CONFIG FIGDIR

Writes FIGDIR/geometry.pdf, basis.pdf, sampling.pdf and concepts.tex.
"""
import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from matplotlib.patches import Circle, Rectangle

from style import plt, WIRE, INK, MUTED, MESH, SERIES, macro

ANG = 35.707
PLANES = [("g", 14.13), ("u", 9.42), ("v", 4.71), ("w", 0.0)]
P = 4.71
YMESH = -4.79


def slice_offsets(m, z):
    out = {"g": 0.0, "w": 0.0}
    for name, ang in (("u", -ANG), ("v", ANG)):
        a = math.radians(ang)
        xi = m * P * math.cos(a) - z * math.sin(a)
        off = m * P - xi
        out[name] = (off + 0.5 * P) % P - 0.5 * P
    return out


def draw_cell(ax, offs, title):
    for k in range(0, 3):
        for name, y in PLANES:
            x = k * P + offs.get(name, 0.0)
            ax.add_patch(Circle((x, y), 0.4, color=WIRE[name], zorder=3))
    for name, y in PLANES:
        ax.text(-1.0 * P, y, name.upper(), color=WIRE[name], va="center", fontsize=8)
    ax.axhline(YMESH, color=MESH, lw=2)
    ax.text(-1.0 * P, YMESH + 1.0, "mesh", color=MESH, va="bottom", fontsize=7)
    ax.add_patch(Rectangle((-0.5 * P, YMESH), P, 22 - YMESH, color=SERIES[0], alpha=0.08, lw=0))
    ax.text(0.7 * P, 20.0, "to cathode\n($y$ = 204.7 mm)", color=INK, fontsize=7, va="center")
    ax.annotate("", (0.55 * P, 22.5), (0.55 * P, 17.5), arrowprops=dict(arrowstyle="->", color=INK))
    ax.text(0.0, YMESH - 1.2, "periodic cell", color=SERIES[0], fontsize=6.5, ha="center", va="top")
    ax.set_xlim(-1.1 * P, 2.6 * P)
    ax.set_ylim(-6.5, 23)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ [mm]")
    ax.set_ylabel("$y$ [mm]")
    ax.set_title(title, color=INK, fontsize=9)
    ax.grid(False)


def segments(ax, ang, offset, lw, color, xlim, zlim, n=40, alpha=1.0, emph=None):
    a = math.radians(ang)
    nvec = np.array([math.cos(a), -math.sin(a)])
    dvec = np.array([math.sin(a), math.cos(a)])
    for m in range(-n, n + 1):
        c = (offset + m * P) * nvec
        pts = np.array([c - 200 * dvec, c + 200 * dvec])
        kw = dict(color=color, lw=lw, alpha=alpha)
        if emph is not None and m in emph:
            kw.update(lw=2.6, alpha=1.0, color=emph[m])
        ax.plot(pts[:, 0], pts[:, 1], **kw)
    ax.set_xlim(*xlim)
    ax.set_ylim(*zlim)


def fig_geometry(out):
    fig = plt.figure(figsize=(7.2, 6.6))
    ax1 = fig.add_subplot(2, 2, 1)
    draw_cell(ax1, {}, "(a) aligned 2D")
    k = 5
    z = (k + 0.5) * (P / math.sin(math.radians(ANG))) / 8
    offs = slice_offsets(k, z)
    ax2 = fig.add_subplot(2, 2, 2)
    draw_cell(ax2, offs, f"(b) phase slice ($m$={k}, $z$={z:.2f} mm)")
    for name in ("u", "v"):
        y = dict(PLANES)[name]
        ax2.annotate("", (offs[name], y + 1.1), (0.0, y + 1.1),
                     arrowprops=dict(arrowstyle="->", color=WIRE[name], lw=1.0))
        ax2.text(0.5 * offs[name], y + 1.6, f"$\\delta_{name.upper()}$", color=WIRE[name],
                 fontsize=7, ha="center")

    xlim, zlim = (-12, 12), (-12, 12)
    ax3 = fig.add_subplot(2, 2, 3)
    segments(ax3, 0.0, 0.0, 0.9, WIRE["w"], xlim, zlim)
    segments(ax3, -ANG, 0.0, 0.9, WIRE["u"], xlim, zlim, alpha=0.8)
    segments(ax3, ANG, 0.0, 0.9, WIRE["v"], xlim, zlim, alpha=0.8)
    ax3.set_aspect("equal")
    ax3.set_xlabel("$x$ [mm]")
    ax3.set_ylabel("$z$ (along W) [mm]")
    ax3.set_title("(c) crossed planes (from the cathode)", color=INK, fontsize=9)
    ax3.grid(False)
    for name, ang, pos in (("U", -ANG, (-9, 10.3)), ("V", ANG, (6.5, 10.3)), ("W", 0.0, (0.5, -11.2))):
        ax3.text(*pos, f"{name} ({ang:+.1f}$^\\circ$)", fontsize=7, color=INK,
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))

    # (d) Full 3D: one sensing W wire with images; the charge on crossing
    # V wires drawn as a modulation along them (illustrative).
    ax4 = fig.add_subplot(2, 2, 4)
    N = 8
    xl, zl = (-45, 45), (-30, 30)
    segments(ax4, 0.0, 0.0, 0.4, WIRE["w"], xl, zl, n=12, alpha=0.5,
             emph={0: INK, N: MUTED, -N: MUTED})
    a = math.radians(ANG)
    nv, dv = np.array([math.cos(a), -math.sin(a)]), np.array([math.sin(a), math.cos(a)])
    from matplotlib.collections import LineCollection
    t = np.linspace(-60, 60, 600)
    for m in range(-14, 15):
        c = m * P * nv
        pts = c[None] + t[:, None] * dv[None]
        # induced charge concentrated where the V wire passes the sensing wire
        # (and its images): a sum of bumps along the wire.
        lam = sum(np.exp(-np.abs(pts[:, 0] - j * N * P) / 6.0) for j in (-1, 0, 1))
        segs = np.stack((pts[:-1], pts[1:]), axis=1)
        ax4.add_collection(LineCollection(segs, linewidths=0.3 + 3.5 * lam[:-1],
                                          colors=WIRE["v"], alpha=0.8))
    ax4.set_xlim(*xl)
    ax4.set_ylim(*zl)
    ax4.set_aspect("equal")
    ax4.set_xlabel("$x$ [mm]")
    ax4.set_ylabel("$z$ [mm]")
    ax4.set_title(f"(d) full 3D weighting: sensing W wire, images every {N}$p$", color=INK, fontsize=9)
    ax4.text(-43, -28, "V wires: line width ~ induced charge\nper length (illustrative)",
             fontsize=6.5, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    ax4.grid(False)
    fig.tight_layout()
    fig.savefig(out / "geometry.pdf")
    return offs, z


def fig_basis(out):
    from firep.siren import HarmonicBaseline
    torch.set_default_dtype(torch.float64)
    r = 0.076
    stub = SimpleNamespace(ylo=-4.79, yhi=204.71, width=P, v_ground=0.0, v_cathode=0.0,
                           cx=np.array([0.0]), cy=np.array([0.0]), cr=np.array([r]))
    hb = HarmonicBaseline(stub, "wires", 1, 64)
    xs = np.linspace(-1.5 * P, 1.5 * P, 361)
    ys = np.linspace(-4.79, 1.5 * P, 241)
    X, Y = np.meshgrid(xs, ys)
    pts = torch.as_tensor(np.column_stack((X.ravel(), Y.ravel())))
    B = hb.basis(pts).numpy().reshape(len(ys), len(xs), 3)
    inside = np.hypot(np.mod(X + 0.5 * P, P) - 0.5 * P, Y) < r
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    titles = ["monopole $\\psi_i$ (line charge)", "$x$-dipole $r_i\\,\\partial_{x_i}\\psi_i$",
              "$y$-dipole $r_i\\,\\partial_{y_i}\\psi_i$"]
    for j, ax in enumerate(axs):
        f = np.ma.array(B[:, :, j], mask=inside)
        if j == 0:
            lo, hi = np.percentile(f.compressed(), [1, 97])
            lev, cmap = np.linspace(lo, hi, 25), "Blues"
        else:
            lim = np.percentile(np.abs(f.compressed()), 92)
            lev, cmap = np.linspace(-lim, lim, 25), "RdBu_r"
        ax.contourf(X, Y, f, levels=lev, cmap=cmap, extend="both")
        ax.contour(X, Y, f, levels=lev[::2], colors="k", linewidths=0.3)
        for k in (-1, 0, 1):
            ax.add_patch(Circle((k * P, 0), 0.12, color=INK))
        ax.axhline(-4.79, color=MESH, lw=2)
        ax.set_aspect("equal")
        ax.set_title(titles[j], color=INK, fontsize=8.5)
        ax.set_xlabel("$x$ [mm]")
        ax.grid(False)
    axs[0].set_ylabel("$y$ [mm]")
    fig.tight_layout()
    fig.savefig(out / "basis.pdf")


def fig_sampling(cfg_path, out):
    from firep import config as C, bias as B
    from firep.geometry import Geometry, Sampler
    cfg = C.load_with_overrides(cfg_path, ())
    geom = Geometry(cfg, B.solve(cfg))
    s = Sampler(geom, 1, cfg.sampling.near_factor)
    bulk = s.bulk(cfg.sampling.n_bulk)
    near = s.near(cfg.sampling.n_near)
    faces = np.vstack([s.face(cfg.sampling.n_face, y) for y in (geom.ylo, geom.yhi)])
    surf, _ = s.surfaces(cfg.sampling.n_surface)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.4), gridspec_kw=dict(width_ratios=[1, 1.3, 1.3]))
    kw = dict(s=1.0, lw=0)
    for ax, (xl, yl) in zip(axs, (((geom.xlo, geom.xhi), (geom.ylo - 3, geom.yhi + 3)),
                                  ((geom.xlo, geom.xhi), (-5.5, 16)),
                                  ((-0.6, 0.6), (4.11, 5.31)))):
        ax.scatter(bulk[:, 0], bulk[:, 1], color=SERIES[0], label=f"bulk ({len(bulk)})", **kw)
        ax.scatter(near[:, 0], near[:, 1], color=SERIES[1], label=f"near-wire ({len(near)})", **kw)
        ax.scatter(faces[:, 0], faces[:, 1], color=MESH, label=f"faces ({len(faces)})", s=3, lw=0)
        ax.scatter(surf[:, 0], surf[:, 1], color=INK, label=f"wire surfaces ({len(surf)})", s=2, lw=0)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_xlabel("$x$ [mm]")
        ax.grid(False)
    axs[0].set_ylabel("$y$ [mm]")
    axs[0].set_title("whole cell", color=INK, fontsize=8.5)
    axs[1].set_title("wire planes", color=INK, fontsize=8.5)
    axs[2].set_title("around a V wire", color=INK, fontsize=8.5)
    axs[2].set_aspect("equal")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, markerscale=4, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "sampling.pdf")
    return dict(bulk=len(bulk), near=len(near), faces=len(faces), surf=len(surf))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("figdir")
    a = ap.parse_args()
    out = Path(a.figdir)
    offs, z = fig_geometry(out)
    fig_basis(out)
    n = fig_sampling(a.config, out)
    period = P / math.sin(math.radians(ANG))
    lines = [macro("cPeriod", f"{period:.2f}"), macro("cSliceZ", f"{z:.2f}"),
             macro("cSliceU", f"{offs['u']:.2f}"), macro("cSliceV", f"{offs['v']:.2f}"),
             macro("cNbulk", str(n["bulk"])), macro("cNnear", str(n["near"])),
             macro("cNface", str(n["faces"] // 2)), macro("cNsurf", str(n["surf"] // 4))]
    (out / "concepts.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
