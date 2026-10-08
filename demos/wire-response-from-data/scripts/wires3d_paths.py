#!/usr/bin/env python3
"""Pictures of electron paths through the crossed PDHD wire planes.

    wires3d_paths.py CONFIG OUT.pdf [--vw V] [--title TEXT] [--device cuda]

The full 3D drift field (firep.wires3d), electrons from y = 100 mm at a set
of starting points spread across one W wire cell and along it, so they meet
the U and V wires at different phases.  Drawn near the wires from several
viewpoints, with the wires of G, U, V and W, each path coloured by the
electrode it ends on.  Meant to give a feel for the 3D geometry, not to make
a quantitative point.
"""
import argparse
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from firep import config as C, crossed as X, wires3d as W

ANGLES = {"u": -35.707, "v": 35.707}
COLORS = {"v": "#2a78d6", "w": "#eb6834", "mesh": "#1baf7a", "u": "#eda100", "g": "#e87ba4"}
WIRE = {"g": "#6e6e6e", "u": "#eda100", "v": "#2a78d6", "w": "#eb6834"}
NAME = {"v": "V", "w": "W", "mesh": "mesh", "u": "U", "g": "G"}


def wire_segments(plane, xlim, zlim):
    """Segments (x0, z0, x1, z1) of plane P's wires inside the box."""
    n, d = W.unit_vectors(plane.a)
    corners = np.array([[x, z] for x in xlim for z in zlim])
    xi = corners @ n
    out = []
    for j in range(int(np.floor(xi.min() / plane.pitch)) - 1, int(np.ceil(xi.max() / plane.pitch)) + 2):
        base = (j * plane.pitch + plane.offset) * n
        # clip the line base + t d to the box
        ts = []
        for k, lim in ((0, xlim), (1, zlim)):
            if abs(d[k]) < 1e-12:
                if not lim[0] <= base[k] <= lim[1]:
                    ts = None
                    break
                continue
            ts.append(sorted(((lim[0] - base[k]) / d[k], (lim[1] - base[k]) / d[k])))
        if ts is None:
            continue
        lo = max([t[0] for t in ts] + [-1e9])
        hi = min([t[1] for t in ts] + [1e9])
        if hi > lo:
            a, b = base + lo * d, base + hi * d
            out.append((a[0], a[1], b[0], b[1]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--vw", type=float, default=None)
    ap.add_argument("--title", default="", help="'{vw}' is replaced by V_W")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ytop", type=float, default=17.0, help="draw paths below this [mm]")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    cfg = C.load_with_overrides(a.config, ())
    planes = X.planes_from_config(cfg, angles=ANGLES, potentials={} if a.vw is None else {"w": a.vw})
    faces = X.faces_from_config(cfg)
    model = W.Wires3D.for_problem(planes, faces, W.Problem("drift"), device=a.device)
    model.fit(n_per=3000, region=dict(angle=0.0, u=(-40, 40), v=(-40, 40)))
    p = next(q.pitch for q in planes if q.name == "w")
    zper = p / math.sin(math.radians(ANGLES["v"]))

    # starts: across W wire 0 at several heights along it
    us = np.array([-0.45, -0.33, -0.21, -0.09, 0.03, 0.15, 0.27, 0.39])
    zs = np.array([0.1, 0.3, 0.5, 0.7, 0.9]) * zper
    U, Z = np.meshgrid(us, zs, indexing="ij")
    starts = np.column_stack((U.ravel() * p + 0.01, np.full(U.size, 100.0), Z.ravel()))
    land = W.drift(model, starts, store_every=1)

    xlim = (-1.6 * p, 1.6 * p)
    zlim = (-1.0, zper + 1.0)
    ylim = (faces[0], a.ytop)
    views = [(18, -62, "oblique"), (2, -90, "along W wires"), (2, 0, "across W wires"),
             (88, -90, "from the cathode")]
    fig = plt.figure(figsize=(12, 13))
    for iv, (elev, azim, label) in enumerate(views):
        ax = fig.add_subplot(2, 2, iv + 1, projection="3d")
        for pl in planes:
            for x0, z0, x1, z1 in wire_segments(pl, xlim, zlim):
                ax.plot([x0, x1], [z0, z1], [pl.y, pl.y], color=WIRE[pl.name],
                        lw=1.4 if pl.name in ("u", "v", "w") else 0.8, alpha=0.9)
        for k, path in enumerate(land.paths):
            m = path[:, 1] <= a.ytop
            ax.plot(path[m, 0], path[m, 2], path[m, 1], color=COLORS.get(land.label[k], "k"),
                    lw=0.8, alpha=0.95)
        ax.set_xlim(*xlim)
        ax.set_ylim(*zlim)
        ax.set_zlim(*ylim)
        ax.set_box_aspect((xlim[1] - xlim[0], zlim[1] - zlim[0], ylim[1] - ylim[0]), zoom=1.0)
        ax.grid(False)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor((1, 1, 1, 0))
            pane.set_edgecolor("#d0d0d0")
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("x [mm]", fontsize=7, labelpad=-2)
        ax.set_ylabel("z along W [mm]", fontsize=7, labelpad=-2)
        ax.set_zlabel("y (drift) [mm]", fontsize=7, labelpad=-2)
        ax.tick_params(labelsize=6, pad=0)
        ax.set_title(label, fontsize=9)
    present = [c for c in ("v", "w", "mesh", "u", "g") if np.any(land.label == c)]
    hand = [plt.Line2D([], [], color=COLORS[c], lw=2) for c in present]
    hand += [plt.Line2D([], [], color=WIRE[n], lw=1.4) for n in ("g", "u", "v", "w")]
    labels = [f"path ends on {NAME[c]}" for c in present] + [f"{n.upper()} wires" for n in "guvw"]
    fig.legend(hand, labels, loc="upper center", ncol=5, frameon=False, fontsize=8)
    if a.title:
        fig.suptitle(a.title.replace("{vw}", f"{a.vw:.1f}" if a.vw is not None else ""),
                     y=0.95, fontsize=10)
    fig.subplots_adjust(left=0.0, right=0.97, bottom=0.01, top=0.92, wspace=0.02, hspace=0.06)
    fig.savefig(a.out, dpi=200)
    names, counts = np.unique(land.label, return_counts=True)
    print(a.out, dict(zip(names, counts)))


if __name__ == "__main__":
    main()
