#!/usr/bin/env python3
"""Figures and LaTeX macros for the quasi-3D note from ``quasi3d.py`` outputs.

    quasi3d_plots.py RUNDIR FIGDIR

Reads RUNDIR/scan/bad-<model>-vw<V>.npz, RUNDIR/vfloat-<model>.json and
RUNDIR/map/{bad-<model>-vw0,bad-<model>-float,good-<model>}.npz.  Writes
FIGDIR/q3d-*.pdf and FIGDIR/q3d.tex (macros).
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

MODELS = ["aligned", "slice", "crossed"]
MODEL_TITLE = {"aligned": "aligned 2D", "slice": "phase slices", "crossed": "crossed 3D"}
# Landing classes in a fixed order, fixed colours (reference categorical slots 1-5).
CLASSES = ["v", "w", "mesh", "u", "g"]
NAMES = {"v": "V", "w": "W", "mesh": "mesh", "u": "U", "g": "G"}
COLORS = {"v": "#2a78d6", "w": "#eb6834", "mesh": "#1baf7a", "u": "#eda100", "g": "#e87ba4"}
OTHER = "#8a8a8a"
INK = "#333333"
CASES = {"BadZero": "bad-{m}-vw0", "BadFloat": "bad-{m}-float", "Good": "good-{m}"}
CASE_TITLE = {"BadZero": r"bad APA, $V_W = 0$", "BadFloat": "bad APA, W floating",
              "Good": "good APA, nominal"}
ANGLE = 35.707
PITCH = 4.71

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888888", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 9})


def load(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def codes(label):
    idx = {c: i for i, c in enumerate(CLASSES)}
    return np.vectorize(lambda s: idx.get(str(s), len(CLASSES)))(label)


CMAP = ListedColormap([COLORS[c] for c in CLASSES] + [OTHER])
NORM = BoundaryNorm(np.arange(len(CLASSES) + 2) - 0.5, len(CLASSES) + 1)


def fractions(label):
    n = label.size
    return {c: float(np.sum(label == c)) / n for c in CLASSES}


def legend_handles(present=CLASSES):
    return [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in present], \
           [f"lands on {NAMES[c]}" for c in present]


def cap(s):
    return s[0].upper() + s[1:]


def macro(name, value):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(name)
    return f"\\newcommand{{\\{name}}}{{{value}}}"


# ---------------------------------------------------------------------------


def fig_geometry(out):
    """Top view of the crossed planes, and the slice offsets along one W wire."""
    a = math.radians(ANGLE)
    zper = PITCH / math.sin(a)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=[1.3, 1]))
    xs = np.arange(-1, 5) * PITCH
    zlim = (0, 2 * zper)
    for x in xs:
        ax[0].plot([x, x], zlim, color=COLORS["w"], lw=1.6)
    for name, sgn in (("u", -1), ("v", 1)):
        # wires: x cos a' - z sin a' = k p with a' = sgn*a
        aa = sgn * a
        for k in range(-12, 12):
            z = np.array(zlim)
            x = (k * PITCH + z * math.sin(aa)) / math.cos(aa)
            ax[0].plot(x, z, color=COLORS[name] if name == "v" else COLORS["u"], lw=0.9,
                       ls="-" if name == "v" else "--")
    ax[0].axhspan(0, zper, color="#000000", alpha=0.05, lw=0)
    ax[0].set(xlim=(-PITCH, 4 * PITCH), ylim=zlim, aspect="equal",
              xlabel="x across W wires [mm]", ylabel="z along W wires [mm]",
              title="looking from the cathode: W (solid), V (solid), U (dashed)")
    hand = [plt.Line2D([], [], color=COLORS["w"], lw=1.6),
            plt.Line2D([], [], color=COLORS["v"], lw=0.9),
            plt.Line2D([], [], color=COLORS["u"], lw=0.9, ls="--")]
    ax[0].legend(hand, ["W (and G)", "V", "U"], frameon=False, loc="upper right", fontsize=8)

    z = np.linspace(0, zper, 400)
    for m, ls in ((0, "-"), (1, "--"), (2, ":")):
        for name, sgn in (("u", -1), ("v", 1)):
            aa = sgn * a
            xi = m * PITCH * math.cos(aa) - z * math.sin(aa)
            off = np.mod(m * PITCH - xi + 0.5 * PITCH, PITCH) - 0.5 * PITCH
            off[1:][np.abs(np.diff(off)) > 0.5 * PITCH] = np.nan   # no wrap lines
            ax[1].plot(z, off / PITCH, ls=ls, color=COLORS[name], lw=1.5,
                       label=f"{NAMES[name]}, W wire {m}")
    ax[1].set(xlabel="z along the W wire [mm]", ylabel="U/V lattice shift [pitch]",
              xlim=(0, zper), ylim=(-0.5, 0.5),
              title=f"phase-slice offsets (period {zper:.2f} mm)")
    ax[1].legend(frameon=False, fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_maps(maps, out):
    """Landing class against (u, z) on W wire 0, per case and model."""
    fig, axs = plt.subplots(3, 3, figsize=(10, 9), sharex=True)
    for i, case in enumerate(CASES):
        for j, m in enumerate(MODELS):
            d = maps[case][m]
            img = codes(d["label"][:, :, 0]).T
            ax = axs[i, j]
            ax.imshow(img, origin="lower", aspect="auto", cmap=CMAP, norm=NORM,
                      extent=(-0.5, 0.5, 0, float(d["zper"])), interpolation="nearest")
            vw = float(d["vw"])
            sub = "" if case == "Good" else (f", $V_W = {vw:.1f}$ V")
            ax.set_title(f"{CASE_TITLE[case]} ({MODEL_TITLE[m]}{sub})", fontsize=8)
            if i == 2:
                ax.set_xlabel("impact u across W wire 0 [pitch]")
            if j == 0:
                ax.set_ylabel("z along W wire [mm]")
            for g in np.arange(-5, 6) * 0.1:
                ax.axvline(g, color="white", lw=0.4, alpha=0.6)
    h, l = legend_handles()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)


def fig_wires(d, out, title):
    """Crossed-model landing on each of the eight W wires."""
    nw = d["label"].shape[2]
    fig, axs = plt.subplots(1, nw, figsize=(11, 3.4), sharey=True)
    for k in range(nw):
        img = codes(d["label"][:, :, k]).T
        axs[k].imshow(img, origin="lower", aspect="auto", cmap=CMAP, norm=NORM,
                      extent=(-0.5, 0.5, 0, float(d["zper"])), interpolation="nearest")
        axs[k].set_title(f"W wire {k}", fontsize=8)
        axs[k].set_xticks([-0.5, 0, 0.5])
        axs[k].set_xlabel("u [pitch]")
    axs[0].set_ylabel("z along W wire [mm]")
    h, l = legend_handles()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False)
    fig.suptitle(title, y=0.88, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out)
    plt.close(fig)


def fig_average(maps, out):
    """Landing probability against u, averaged along the W wire and over wires:
    the 2D landing model each approach implies."""
    fig, axs = plt.subplots(3, 3, figsize=(10, 7.6), sharex=True, sharey=True)
    for i, case in enumerate(CASES):
        for j, m in enumerate(MODELS):
            d = maps[case][m]
            lab = d["label"]
            u = d["u"]
            # fold onto |u|: the cell is mirror symmetric only on average
            ax = axs[i, j]
            bottom = np.zeros(len(u))
            for c in CLASSES:
                pc = np.mean(lab == c, axis=(1, 2))
                if not np.any(pc):
                    continue
                ax.fill_between(u, bottom, bottom + pc, step="mid", color=COLORS[c], lw=0)
                bottom = bottom + pc
            ax.set_title(f"{CASE_TITLE[case]} ({MODEL_TITLE[m]})", fontsize=8)
            ax.set_xlim(-0.5, 0.5)
            ax.set_ylim(0, 1)
            if i == 2:
                ax.set_xlabel("impact u across the W wire [pitch]")
            if j == 0:
                ax.set_ylabel("fraction landing")
    h, l = legend_handles()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out)
    plt.close(fig)


def fig_average_plane(maps, plane, out, nbins=40):
    """As fig_average, but averaged along the U or V wires: landing fraction
    against the start impact across that plane's wires.

    crossed: each electron's position relative to the plane's wires in 3D
    (``phase_<plane>``); over a patch several pitches wide in both directions
    this averages along those wires.  slice: the position relative to the
    plane's wires *in its slice*, where U and V keep pitch p across x and are
    shifted by ``delta_P(m, z)`` (firep.crossed.slice_offsets).  aligned:
    every plane is over W, so the impact is the W impact."""
    edges = np.linspace(-0.5, 0.5, nbins + 1)
    c = 0.5 * (edges[1:] + edges[:-1])
    name = NAMES[plane]
    fig, axs = plt.subplots(3, 3, figsize=(10, 7.6), sharex=True, sharey=True)
    for i, case in enumerate(CASES):
        for j, m in enumerate(MODELS):
            d = maps[case][m]
            lab = d["label"].ravel()
            U3 = np.broadcast_to(d["u"][:, None, None], d["label"].shape)
            if m == "aligned":
                imp = U3.ravel()
            elif m == "slice":
                a = math.radians({"u": -ANGLE, "v": ANGLE}[plane])
                Z = np.broadcast_to(d["z"][None, :, None], d["label"].shape)
                M = np.broadcast_to(d["m"][None, None, :], d["label"].shape)
                xi = M * PITCH * math.cos(a) - Z * math.sin(a)
                delta = np.mod(M * PITCH - xi + 0.5 * PITCH, PITCH) - 0.5 * PITCH
                imp = (np.mod(U3 - delta / PITCH + 0.5, 1.0) - 0.5).ravel()
            else:
                imp = d[f"phase_{plane}"].ravel()
            b = np.clip(np.digitize(imp, edges) - 1, 0, nbins - 1)
            n = np.bincount(b, minlength=nbins).astype(float)
            ax = axs[i, j]
            bottom = np.zeros(nbins)
            for cl in CLASSES:
                pc = np.bincount(b, weights=(lab == cl).astype(float), minlength=nbins)
                pc = pc / np.maximum(n, 1)
                if not np.any(pc):
                    continue
                ax.fill_between(c, bottom, bottom + pc, step="mid", color=COLORS[cl], lw=0)
                bottom = bottom + pc
            ax.set_title(f"{CASE_TITLE[case]} ({MODEL_TITLE[m]})", fontsize=8)
            ax.set_xlim(-0.5, 0.5)
            ax.set_ylim(0, 1)
            if i == 2:
                ax.set_xlabel(f"impact across the {name} wires [pitch]")
            if j == 0:
                ax.set_ylabel("fraction landing")
    h, l = legend_handles()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out)
    plt.close(fig)


def fig_scan(scan, vfloat, out):
    """Collected fractions against V_W, one panel per class."""
    present = ["v", "w", "mesh", "u"]
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.2), sharex=True)
    styles = {"aligned": dict(ls=":", marker="s"), "slice": dict(ls="--", marker="^"),
              "crossed": dict(ls="-", marker="o")}
    for k, c in enumerate(present):
        ax = axs[k]
        for m in MODELS:
            vws = sorted(scan[m])
            f = [100 * fractions(scan[m][v]["label"])[c] for v in vws]
            ax.plot(vws, f, color=INK, lw=1.2, ms=4, label=MODEL_TITLE[m], **styles[m])
            if m in vfloat:
                ax.axvline(vfloat[m], color=INK, lw=0.6, **{"ls": styles[m]["ls"]})
        ax.set_title(f"lands on {NAMES[c]}", color=INK)
        ax.set_xlabel("$V_W$ [V]")
        ax.spines[["top", "right"]].set_visible(False)
        ax.plot([], [], color=COLORS[c], lw=6)
    axs[0].set_ylabel("fraction of electrons [%]")
    axs[0].legend(frameon=False, fontsize=7)
    fig.text(0.5, 0.005, "vertical lines: each model's floating equilibrium", ha="center",
             fontsize=7, color=INK)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def fig_phases(rand, out):
    """Crossed model, random starts: probability of landing on V, on the mesh
    and on U against the start position relative to the V and W wires (and U
    and V)."""
    rows = ["BadZero", "BadFloat"]
    fig, axs = plt.subplots(2, 3, figsize=(10, 6.4))
    nb = 25
    edges = np.linspace(-0.5, 0.5, nb + 1)
    for i, case in enumerate(rows):
        d = rand[case]
        lab = d["label"].ravel()
        pv, pw, pu = d["phase_v"].ravel(), d["phase_w"].ravel(), d["phase_u"].ravel()
        for j, (c, xa, ya, xn, yn) in enumerate((("v", pw, pv, "W", "V"),
                                                  ("mesh", pw, pv, "W", "V"),
                                                  ("u", pv, pu, "V", "U"))):
            n, _, _ = np.histogram2d(xa, ya, bins=[edges, edges])
            k, _, _ = np.histogram2d(xa[lab == c], ya[lab == c], bins=[edges, edges])
            p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
            ax = axs[i, j]
            from matplotlib.colors import LinearSegmentedColormap
            cmap = LinearSegmentedColormap.from_list("q", ["#ffffff", COLORS[c]])
            im = ax.imshow(p.T, origin="lower", extent=(-0.5, 0.5, -0.5, 0.5), vmin=0, vmax=1,
                           cmap=cmap, aspect="equal")
            ax.set(xlabel=f"start relative to {xn} wires [pitch]",
                   ylabel=f"start relative to {yn} wires [pitch]")
            vw = float(d["vw"])
            ax.set_title(f"P(lands on {NAMES[c]}), {CASE_TITLE[case]}" +
                         ("" if case == "BadZero" else f" ({vw:.1f} V)"), fontsize=8)
            fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_time(maps, out):
    """Transit time from y = 100 mm against u, by landing class: aligned 2D
    (one value per u) against crossed 3D (spread over z and wires)."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, case in zip(axs, ["BadZero", "BadFloat"]):
        for m, kw in (("crossed", dict(s=1, alpha=0.15)), ("aligned", dict(s=6, alpha=1.0))):
            d = maps[case][m]
            lab = d["label"]
            u = np.broadcast_to(d["u"][:, None, None], lab.shape)
            for c in CLASSES:
                sel = lab == c
                if not np.any(sel):
                    continue
                if m == "aligned":
                    sel = sel[:, :1, :1]
                    uu, tt = d["u"][sel[:, 0, 0]], d["time"][:, 0, 0][sel[:, 0, 0]]
                    ax.scatter(uu, tt, color=COLORS[c], edgecolor=INK, linewidth=0.3, **kw)
                else:
                    ax.scatter(u[sel], d["time"][sel], color=COLORS[c], linewidth=0, **kw)
        ax.set(xlabel="impact u across the W wire [pitch]", xlim=(-0.5, 0.5),
               title=f"{CASE_TITLE[case]}: crossed 3D (cloud), aligned 2D (outlined)")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel(r"transit time from $y = 100$ mm [$\mu$s]")
    h, l = legend_handles(["v", "w", "mesh", "u"])
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------------------


def main():
    run, figs = Path(sys.argv[1]), Path(sys.argv[2])
    figs.mkdir(parents=True, exist_ok=True)
    maps = {case: {m: load(run / "map" / (pat.format(m=m) + ".npz")) for m in MODELS}
            for case, pat in CASES.items()}
    scan = {m: {} for m in MODELS}
    for f in sorted((run / "scan").glob("bad-*-vw*.npz")):
        mm = re.fullmatch(r"bad-(\w+)-vw(-?[\d.]+)\.npz", f.name)
        scan[mm.group(1)][float(mm.group(2))] = load(f)
    vfloat = {m: json.load(open(run / f"vfloat-{m}.json"))["vfloat"] for m in MODELS}

    fig_geometry(figs / "q3d-geometry.pdf")
    fig_maps(maps, figs / "q3d-maps.pdf")
    fig_wires(maps["BadFloat"]["crossed"], figs / "q3d-wires.pdf",
              f"crossed 3D, W floating ($V_W = {vfloat['crossed']:.1f}$ V): "
              "the eight W wires sample different U/V crossing patterns")
    fig_average(maps, figs / "q3d-average.pdf")
    fig_average_plane(maps, "u", figs / "q3d-average-u.pdf")
    fig_average_plane(maps, "v", figs / "q3d-average-v.pdf")
    fig_scan(scan, vfloat, figs / "q3d-scan.pdf")
    rand = {"BadZero": load(run / "map" / "bad-crossed-vw0-random.npz"),
            "BadFloat": load(run / "map" / "bad-crossed-float-random.npz")}
    fig_phases(rand, figs / "q3d-phases.pdf")
    fig_time(maps, figs / "q3d-time.pdf")

    lines = [f"% generated by {Path(__file__).name}; do not edit"]
    for m in MODELS:
        lines.append(macro(f"qdVfloat{cap(m)}", f"{vfloat[m]:.1f}"))
        rms = json.loads(str(maps["BadZero"][m]["surface_rms"]))
        lines.append(macro(f"qdSurfRms{cap(m)}", f"{1e3 * max(rms.values()):.0f}"))
    for case in CASES:
        for m in MODELS:
            fr = fractions(maps[case][m]["label"])
            for c in CLASSES:
                lines.append(macro(f"qd{case}{cap(m)}{cap(NAMES[c]) if c != 'mesh' else 'Mesh'}",
                                   f"{100 * fr[c]:.1f}"))
    # Sensitivity of the landing to a wire potential: d(W fraction)/d(V_W) at 0.
    fw = {v: fractions(scan["crossed"][v]["label"])["w"] for v in (0.0, -10.0)}
    lines.append(macro("qdWslope", f"{100 * (fw[0.0] - fw[-10.0]) / 10.0:.2f}"))
    gj = run / "gshift.json"
    if gj.exists():
        for r in json.load(open(gj)):
            tag = ("Zero" if r["vw"] == 0 else "Float") + {0.0: "Gzero", 0.25: "Gquarter",
                                                           0.5: "Ghalf"}[r["g_offset"]]
            for c in ("u", "v", "w", "mesh"):
                key = "Mesh" if c == "mesh" else c.upper()
                lines.append(macro(f"qdShift{tag}{key}", f"{100 * r['frac'].get(c, 0.0):.1f}"))
    tj = run / "transfer-good.json"
    if tj.exists():
        t = json.load(open(tj))
        lines.append(macro("qdMovedCrossed", f"{100 * t['crossed']['moved']:.1f}"))
        lines.append(macro("qdMovedAligned", f"{100 * t['aligned']['moved']:.1f}"))
        edge = 0.5 * (t["crossed"]["moved_by_bin"][0] + t["crossed"]["moved_by_bin"][-1])
        lines.append(macro("qdMovedEdge", f"{100 * edge:.0f}"))
    sj = run / "siren.json"
    if sj.exists():
        rows = json.load(open(sj))
        for tag, r in zip(("Zero", "Float"), rows):
            lines.append(macro(f"qdSiren{tag}Before",
                               f"{1e3 * max(v['rms'] for v in r['before'].values()):.0f}"))
            lines.append(macro(f"qdSiren{tag}After",
                               f"{1e3 * max(v['rms'] for v in r['after'].values()):.0f}"))
            lines.append(macro(f"qdSiren{tag}Changed", f"{100 * r['changed']:.2f}"))
            lines.append(macro(f"qdSiren{tag}Steps", str(r["history"][-1]["step"])))
    d = maps["BadZero"]["crossed"]
    lines.append(macro("qdNu", str(len(d["u"]))))
    lines.append(macro("qdNz", str(len(d["z"]))))
    lines.append(macro("qdNwires", str(len(d["m"]))))
    lines.append(macro("qdZper", f"{float(d['zper']):.2f}"))
    (figs / "q3d.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
