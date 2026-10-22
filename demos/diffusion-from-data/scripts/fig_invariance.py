#!/usr/bin/env python3
"""The time spacing of drifting electrons is set in the bulk and does not
depend on the local speed downstream.

    fig_invariance.py FIGDIR [--run nominal] [--device cuda]

A toy with a sharp speed boundary, and electrons traced through the solved
full-3D SBND field: K electrons start on one vertical line above the wires,
spaced dy apart in height, so they enter the cell dt = dy / v_bulk apart.
Measures their spacing in time when they pass given heights and at
arrival, and their spacing in space at common times.
Writes FIGDIR/invariance.pdf and invariance.tex (macros).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbnd  # noqa: E402
from style import plt, SERIES, MUTED, WIRE, INK, macro  # noqa: E402

K = 5
DY = 0.37         # mm between neighbours (not a multiple of the tracing step)
Y0 = 30.0         # mm, height of the lowest start


def trace(run, x0, z0, device):
    import torch
    from firep import wires3d as W
    torch.set_default_dtype(torch.float64)
    planes, faces = sbnd.planes_and_faces(run)
    dm = W.Wires3D.for_problem(planes, faces, W.Problem("drift"), 2.2, 3, device=device)
    dm.fit(n_per=max(3000, dm.ncols), region=dict(angle=0.0, u=(-30, 30), v=(-30, 30)))
    st = np.array([[x0, Y0 + k * DY, z0] for k in range(K)])
    land = W.drift(dm, st, store_every=1, temperature=run.temperature, step_max=0.05)
    e_bulk = float(np.linalg.norm(dm.efield(np.array([[x0, 50.0, z0]]))[0]))
    return land, e_bulk, dm


def tex_sci(x):
    m, e = f"{x:.0e}".split("e")
    return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"


def passage_time(path, h):
    """First time a path crosses height h (linear interpolation)."""
    y, t = path[:, 1], path[:, 3]
    i = np.flatnonzero((y[:-1] >= h) & (y[1:] < h))
    if not len(i):
        return np.nan
    i = i[0]
    return t[i] + (h - y[i]) * (t[i + 1] - t[i]) / (y[i + 1] - y[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figdir")
    ap.add_argument("--run", default="nominal")
    ap.add_argument("--x0", type=float, default=0.7, help="start across the W pitch [mm]")
    ap.add_argument("--z0", type=float, default=1.0, help="start along the W wire [mm]")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    fig = Path(a.figdir)
    run = sbnd.RUNS[a.run]
    land, e_bulk, dm = trace(run, a.x0, a.z0, a.device)
    vb = float(sbnd.walkowiak_speed(e_bulk, run.temperature))
    dt0 = DY / vb
    paths = land.paths
    # common start time: the lowest electron's start is t = 0; electron k is
    # higher, so it passes Y0 at t = passage_time(k, Y0); align on that.
    tY0 = np.array([passage_time(p, Y0) if k else 0.0 for k, p in enumerate(paths)])
    shifted = [np.column_stack((p[:, :3], p[:, 3] - tY0[k] + k * dt0)) for k, p in enumerate(paths)]
    # shifted[k]: electron k on a common clock where all pass Y0 at k*dt0
    # (equivalently: they started at the same time, k*DY apart).
    heights = np.array([20.0, 10.0, 7.0, 6.2, 5.0, 3.5, 3.1, 2.0, 1.0, 0.5])
    tgap = []
    for h in heights:
        tp = np.array([passage_time(p, h) for p in shifted])
        tgap.append(np.diff(tp))
    tgap = np.array(tgap)                                           # (nh, K-1)
    arrive = np.array([p[-1, 3] for p in shifted])
    agap = np.diff(arrive)
    labels = list(land.label)
    # spatial spacing at common times, against the mean height of the pair
    tgrid = np.linspace(shifted[0][0, 3], min(p[-1, 3] for p in shifted), 4000)
    ys = np.array([np.interp(tgrid, p[:, 3], p[:, 1]) for p in shifted])   # (K, nt)
    sgap = ys[1:] - ys[:-1]                                         # >0: upper minus lower
    ymid = 0.5 * (ys[1:] + ys[:-1])
    # local speed at the pair's mean height, along the lowest electron's path
    p0 = shifted[0]
    e0 = np.linalg.norm(dm.efield(p0[:, :3]), axis=1)
    v0 = sbnd.walkowiak_speed(e0, run.temperature)

    fg, ax = plt.subplots(1, 3, figsize=(7.6, 2.7))
    # (a) toy: sharp boundary at y = 0, speed v above and 2v below; electrons
    # enter one time unit (dt) apart at y = 4.
    def toy(t, k):
        tb = k + 4.0
        return np.where(t < k, np.nan, np.where(t < tb, 4.0 - (t - k), -2.0 * (t - tb)))
    t = np.linspace(0, 12, 1200)
    for k in range(4):
        ax[0].plot(t, toy(t, k), color=SERIES[0], lw=1.2)
    ax[0].axhline(0, color=MUTED, lw=0.8, ls="--")
    ax[0].text(9.0, 0.3, "speed $v$", fontsize=7, color=INK)
    ax[0].text(9.0, -0.8, "speed $2v$", fontsize=7, color=INK)
    arr = dict(arrowstyle="<->", lw=0.9, shrinkA=0, shrinkB=0)
    # time gaps (horizontal): above at y = 3, below at y = -1
    ax[0].annotate("", (1.0, 3.0), (2.0, 3.0), arrowprops=dict(color=SERIES[1], **arr))
    ax[0].text(1.5, 3.25, "$\\delta t$", color=SERIES[1], fontsize=7, ha="center")
    ax[0].annotate("", (4.5, -1.0), (5.5, -1.0), arrowprops=dict(color=SERIES[1], **arr))
    ax[0].text(5.0, -0.75, "$\\delta t$", color=SERIES[1], fontsize=7, ha="center")
    # space gaps (vertical) at fixed time: above at t = 2.5, below at t = 6
    ax[0].annotate("", (2.5, 1.5), (2.5, 2.5), arrowprops=dict(color=SERIES[2], **arr))
    ax[0].text(2.65, 1.95, "$v\\,\\delta t$", color=SERIES[2], fontsize=7)
    ax[0].annotate("", (6.0, -4.0), (6.0, -2.0), arrowprops=dict(color=SERIES[2], **arr))
    ax[0].text(6.15, -3.1, "$2v\\,\\delta t$", color=SERIES[2], fontsize=7)
    ax[0].set_xlim(0, 11.5)
    ax[0].set_ylim(-4.6, 4.3)
    ax[0].set_xlabel("time")
    ax[0].set_ylabel("height")
    ax[0].set_title("(a) sharp speed boundary", fontsize=9)
    ax[0].set_xticks([])
    ax[0].set_yticks([])
    # (b) firep world lines through the planes
    for k, p in enumerate(shifted):
        sel = p[:, 1] < 12
        ax[1].plot(p[sel, 3], p[sel, 1], color=SERIES[0], lw=1.0)
    for nm, yp in (("U", 6.0), ("V", 3.0), ("W", 0.0)):
        ax[1].axhline(yp, color=WIRE[{"U": "u", "V": "v", "W": "w"}[nm]], lw=0.8, ls=":")
        ax[1].text(ax[1].get_xlim()[0], yp + 0.2, nm, fontsize=7, color=WIRE[{"U": "u", "V": "v", "W": "w"}[nm]])
    ax[1].set_xlabel("time [$\\mu$s]")
    ax[1].set_ylabel("height above W [mm]")
    ax[1].set_title(f"(b) {K} electrons, SBND full 3D", fontsize=9)
    # (c) gaps
    hh = np.linspace(0.3, 25, 300)
    for j in range(K - 1):
        ok = (ymid[j] > 0.3) & (ymid[j] < 25)
        ax[2].plot(ymid[j][ok], sgap[j][ok] / DY, color=SERIES[2], lw=1.0, alpha=0.8,
                   label="space gap / bulk gap" if j == 0 else None)
    ax[2].plot(p0[:, 1], v0 / vb, color=MUTED, lw=0.9, ls="--", label="$v_{\\rm local}/v_{\\rm bulk}$")
    ax[2].plot(heights, tgap.mean(axis=1) / dt0, "o", ms=3.5, color=SERIES[1],
               label="time gap / $\\delta t$")
    ax[2].set_xscale("log")
    ax[2].set_xlim(0.3, 25)
    ax[2].set_ylim(0, 3.2)
    ax[2].set_xlabel("height above W [mm]")
    ax[2].set_ylabel("ratio")
    ax[2].set_title("(c) spacing in space and time", fontsize=9)
    ax[2].legend(fontsize=6.5, loc="upper right")
    fg.tight_layout()
    fg.savefig(fig / "invariance.pdf")

    M = [macro("InvDy", f"{DY:g}"), macro("InvK", f"{K}"), macro("InvVb", f"{vb:.3f}"),
         macro("InvDt", f"{dt0:.4f}"),
         macro("InvTgapDev", tex_sci(np.nanmax(np.abs(tgap / dt0 - 1)))),
         macro("InvAgapDev", tex_sci(np.max(np.abs(agap / dt0 - 1)))),
         macro("InvSgapMax", f"{np.nanmax(np.where((ymid > 0.3) & (ymid < 25), sgap, np.nan)) / DY:.1f}"),
         macro("InvLanded", "/".join(labels))]
    (fig / "invariance.tex").write_text("\n".join(M) + "\n")
    print("\n".join(M))
    print("time gaps / dt at heights", dict(zip(heights, np.round(tgap.mean(axis=1) / dt0, 5))))
    print("arrival gaps / dt", np.round(agap / dt0, 5))


if __name__ == "__main__":
    main()
