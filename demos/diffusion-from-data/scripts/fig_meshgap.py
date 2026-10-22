#!/usr/bin/env python3
"""Transparency against the (unknown) W-to-mesh distance.

    fig_meshgap.py FIGDIR [--gaps 1 2 3 ...] [--n 3000] [--device cuda]

For each gap: the plane-averaged gap fields and Bunemann ratios (firep
bias), and the fraction of electrons from the response plane that end on
each plane in full 3D with SBND's lattice registration (drift solve and
tracing only).  Also Garfield's cell (ground 20 mm, cathode 204 mm).
Writes FIGDIR/meshgap.tex (macros), tab-meshgap.tex, meshgap.pdf.
"""
import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbnd  # noqa: E402
from style import plt, SERIES, MUTED, WIRE, INK, macro  # noqa: E402


def trace(run, n, device, seed=0, aligned=False):
    """Landing fractions of electrons from the response plane; full 3D with
    the run's registration, or ``aligned`` 2D (all planes parallel, stacked)."""
    import torch
    from firep import wires3d as W
    torch.set_default_dtype(torch.float64)
    if aligned:
        planes, faces = sbnd.planes_and_faces(replace(run, delta=0.0), angles={k: 0.0 for k in sbnd.PLANES})
    else:
        planes, faces = sbnd.planes_and_faces(run)
    dm = W.Wires3D.for_problem(planes, faces, W.Problem("drift"), 2.2, 3, device=device)
    dm.fit(n_per=max(3000, dm.ncols), region=dict(angle=0.0, u=(-30, 30), v=(-30, 30)))
    rng = np.random.default_rng(seed)
    st = np.column_stack((rng.uniform(-0.5, 0.5, n) * sbnd.PITCH, np.full(n, sbnd.RESPONSE_PLANE),
                          rng.uniform(0, sbnd.PERIOD, n)))
    land = W.drift(dm, st, temperature=run.temperature)
    return {k: float(np.mean(land.label == k)) for k in ("u", "v", "w")}


def fields(run):
    from firep import bias as B
    sol = B.solve(sbnd.load_config(run))
    g = {x.name: x.field for x in sol.gaps}
    return g["cathode-u"], g["u-v"], g["v-w"], g["w-ground"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figdir")
    ap.add_argument("--gaps", type=float, nargs="+", default=[1, 2, 3, 4, 5, 6, 8, 10, 15, 20])
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    fig = Path(a.figdir)
    need = (1 + 2 * math.pi * sbnd.RADIUS / sbnd.PITCH) / (1 - 2 * math.pi * sbnd.RADIUS / sbnd.PITCH)
    base = sbnd.RUNS["nominal"]
    rows = []
    for gap in a.gaps:
        run = replace(base, mesh_gap=gap)
        ed, euv, evw, ewm = fields(run)
        lf = trace(run, a.n, a.device)
        l2 = trace(run, a.n, a.device, aligned=True)
        rows.append(dict(label=f"{gap:g}", gap=gap, ed=ed, euv=euv, evw=evw, ewm=ewm,
                         ru=euv / ed, rv=evw / euv, **{f"land_{k}": v for k, v in lf.items()},
                         **{f"land2_{k}": v for k, v in l2.items()}))
        print(rows[-1], flush=True)
    gf = sbnd.RUNS["gfgeom"]
    ed, euv, evw, ewm = fields(gf)
    lf = trace(replace(gf, delta=sbnd.DELTA_SBND), a.n, a.device)
    l2 = trace(gf, a.n, a.device, aligned=True)
    rows.append(dict(label="Garfield cell", gap=20.0, ed=ed, euv=euv, evw=evw, ewm=ewm,
                     ru=euv / ed, rv=evw / euv, **{f"land_{k}": v for k, v in lf.items()},
                     **{f"land2_{k}": v for k, v in l2.items()}))
    print(rows[-1], flush=True)

    L = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule",
         " & & & & & \\multicolumn{2}{c}{full 3D} & \\multicolumn{2}{c}{aligned 2D} \\\\",
         "mesh gap [mm] & $E_{UV}$ & $E_{VW}$ & ratio U & ratio V & on V [\\%] & on U [\\%]"
         " & on V [\\%] & on U [\\%] \\\\",
         "\\midrule"]
    for r in rows:
        L.append(f"{r['label']} & {r['euv']:.0f} & {r['evw']:.0f} & {r['ru']:.3f} & {r['rv']:.3f} & "
                 f"{100 * r['land_v']:.2f} & {100 * r['land_u']:.2f} & "
                 f"{100 * r['land2_v']:.2f} & {100 * r['land2_u']:.2f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (fig / "tab-meshgap.tex").write_text("\n".join(L) + "\n")

    sel = [r for r in rows if r["label"] != "Garfield cell"]
    g = np.array([r["gap"] for r in sel])
    fg, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax[0].plot(g, [r["ru"] for r in sel], "o-", ms=3, color=WIRE["u"], label="across U")
    ax[0].plot(g, [r["rv"] for r in sel], "o-", ms=3, color=WIRE["v"], label="across V")
    ax[0].axhline(need, color=MUTED, ls="--", lw=1)
    ax[0].text(g[-1], need * 1.003, "Bunemann", color=MUTED, fontsize=7, ha="right", va="bottom")
    ax[0].set_xlabel("W-to-mesh distance [mm]")
    ax[0].set_ylabel("field ratio below/above")
    ax[0].set_title("(a) plane-averaged fields", fontsize=9)
    ax[0].legend(fontsize=7)
    ax[1].plot(g, [100 * r["land_v"] for r in sel], "o-", ms=3, color=WIRE["v"], label="on V, full 3D")
    ax[1].plot(g, [100 * r["land_u"] for r in sel], "o-", ms=3, color=WIRE["u"], label="on U, full 3D")
    ax[1].plot(g, [100 * r["land2_v"] for r in sel], "s--", ms=3, mfc="none", color=WIRE["v"],
               label="on V, aligned 2D")
    ax[1].plot(g, [100 * r["land2_u"] for r in sel], "s--", ms=3, mfc="none", color=WIRE["u"],
               label="on U, aligned 2D")
    for k in (0, 1):
        ax[k].axvline(base.mesh_gap, color=INK, ls="--", lw=0.9)
    ax[0].text(base.mesh_gap + 0.3, ax[0].get_ylim()[0] + 0.02 * np.ptp(ax[0].get_ylim()),
               f"used: {base.mesh_gap:g} mm", fontsize=7, color=INK)
    ax[1].set_xlabel("W-to-mesh distance [mm]")
    ax[1].set_ylabel("electrons lost [%]")
    ax[1].set_title(f"(b) traced ({a.n} electrons per point)", fontsize=9)
    ax[1].legend(fontsize=7)
    fg.tight_layout()
    fg.savefig(fig / "meshgap.pdf")
    # smallest gap at which both ratios pass
    ok = [r["gap"] for r in sel if r["ru"] >= need and r["rv"] >= need]
    M = [macro("MeshGapPass", f"{min(ok):g}" if ok else "none"),
         macro("GfEuv", f"{rows[-1]['euv']:.0f}"), macro("GfEvw", f"{rows[-1]['evw']:.0f}"),
         macro("GfRatioU", f"{rows[-1]['ru']:.3f}"), macro("GfRatioV", f"{rows[-1]['rv']:.3f}"),
         macro("NTrace", f"{a.n}")]
    (fig / "meshgap.tex").write_text("\n".join(M) + "\n")
    print("\n".join(L))
    print("\n".join(M))


if __name__ == "__main__":
    main()
