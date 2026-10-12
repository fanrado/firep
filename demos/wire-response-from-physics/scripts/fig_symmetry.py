#!/usr/bin/env python3
"""Symmetry studies: weighting cell of 21 against 41 wires; drift cell of one
pitch against three.

    fig_symmetry.py RUNDIR FIGDIR [--wires 21,41] [--device cuda:0]

Reads RUNDIR/sym/w{N}-{u,v,w}.pt, RUNDIR/err/aligned-drift.pt,
RUNDIR/sym/drift-cell{1,3}.pt and RUNDIR/sym/full3d-w.npz.  Writes
FIGDIR/sym-potential.pdf, sym-response.pdf, sym-cell.pdf and symmetry.tex.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from style import plt, SERIES, WIRE, INK, MUTED, GEOM, macro, sig

PITCH = 4.71
WORD = {21: "TwentyOne", 41: "FortyOne", 81: "EightyOne", 161: "OneSixtyOne"}
YS = [3.0, 20.0, 100.0]          # heights for potential profiles [mm]
Y0 = 100.0                       # electron start (response plane) [mm]


@torch.no_grad()
def phi(model, xy, dev, dt):
    out = []
    for s in range(0, len(xy), 65536):
        out.append(model(torch.as_tensor(xy[s:s + 65536], device=dev, dtype=dt))[:, 0].double().cpu().numpy())
    return np.concatenate(out)


def shaped(cur, tick, tau=2.0):
    """CR-RC^2-like 2 us shaper (unit area kernel) for display/metrics."""
    t = np.arange(0, 10 * tau, tick)
    k = (t / tau) ** 2 * np.exp(-t / tau)
    k /= k.sum()
    return np.apply_along_axis(lambda c: np.convolve(c, k)[: len(c)], -1, cur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("figdir")
    ap.add_argument("--wires", default="21,41")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    from firep import train as T, response as RS
    rd, out = Path(a.rundir), Path(a.figdir)
    n1, n2 = (int(s) for s in a.wires.split(","))
    lines = []

    # ---- weighting potential profiles, 2D aligned ---------------------------
    models = {}
    for n in (n1, n2):
        for p in "uvw":
            cfg, geom, model, sol = T.load(str(rd / f"sym/w{n}-{p}.pt"), a.device)
            models[n, p] = model
    dev = next(models[n1, "w"].parameters()).device
    dt = next(models[n1, "w"].parameters()).dtype
    xs = np.linspace(0.0, 10.5 * PITCH, 421)

    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
    prof = {}
    for j, y in enumerate(YS):
        xy = np.column_stack((xs, np.full_like(xs, y)))
        f1 = phi(models[n1, "w"], xy, dev, dt)
        f2 = phi(models[n2, "w"], xy, dev, dt)
        prof[y] = (f1, f2)
        ax = axs[0, j]
        ax.semilogy(xs / PITCH, np.abs(f2), color=SERIES[0], label=f"{n2} wires")
        ax.semilogy(xs / PITCH, np.abs(f1), color=SERIES[1], ls="--", label=f"{n1} wires")
        ax.set_title(f"$y$ = {y:g} mm", color=INK)
        axs[1, j].plot(xs / PITCH, f1 - f2, color=GEOM["aligned"], label="aligned 2D")
        axs[1, j].axhline(0, color=MUTED, lw=0.6)
    axs[0, 0].set_ylabel("$|\\phi_W|$")
    axs[1, 0].set_ylabel(f"$\\phi_{{{n1}}} - \\phi_{{{n2}}}$")
    axs[0, 0].legend(fontsize=7)

    # 3D, averaged along W, B_c only.
    z = np.load(rd / "sym/full3d-w.npz")
    x3 = z["x"] / PITCH
    for j, y in enumerate(YS):
        iy = int(np.argmin(np.abs(z["y"] - y)))
        d3 = (z[f"phi{n1}"][iy] - z[f"phi{n2}"][iy]).mean(axis=0)
        axs[1, j].plot(x3, d3, color=GEOM["full3d"], ls="--", label="full 3D (along-W mean)")
        lines.append(macro(f"syThreeDDiffY{['A', 'B', 'C'][j]}", sig(np.abs(d3).max(), 2)))
        axs[1, j].set_xlabel("$x$ across W [pitches]")
    axs[1, 0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / "sym-potential.pdf")

    # Macros: potential at wire offsets 0 and 10, at y = Y0 and y = 20.
    for y, tag in ((100.0, "Hi"), (20.0, "Mid"), (3.0, "Lo")):
        f1, f2 = prof[y]
        for k in (0, 5, 10):
            i = int(np.argmin(np.abs(xs - k * PITCH)))
            lines += [macro(f"syPhi{tag}K{['Zero', 'Five', 'Ten'][k // 5]}A", sig(f1[i], 2)),
                      macro(f"syPhi{tag}K{['Zero', 'Five', 'Ten'][k // 5]}B", sig(f2[i], 2)),
                      macro(f"syPhi{tag}K{['Zero', 'Five', 'Ten'][k // 5]}Rel",
                            f"{100 * (f1[i] / f2[i] - 1):.0f}" if abs(f2[i]) > 0 else "--")]
    info3 = json.loads(str(z["info"]))
    lines += [macro("syThreeDErrA", sig(1e6 * max(v["rms"] for v in info3[str(n1)]["err"].values()), 2)),
              macro("syThreeDErrB", sig(1e6 * max(v["rms"] for v in info3[str(n2)]["err"].values()), 2)),
              macro("syThreeDColsB", str(info3[str(n2)]["ncols"]))]

    # ---- responses ------------------------------------------------------------
    drift = str(rd / "err/aligned-drift.pt")
    resp = {}
    for n in (n1, n2):
        cm = RS.load_combined(drift, {p: str(rd / f"sym/w{n}-{p}.pt") for p in "uvw"}, a.device)
        resp[n] = RS.response(cm, impacts=11, y_start=Y0, tick=0.1, max_time=150.0, n_wires=n1)
    r1, r2 = resp[n1], resp[n2]
    nt = min(r1.current.shape[-1], r2.current.shape[-1])
    c1, c2 = r1.current[..., :nt], r2.current[..., :nt]
    t = r1.time[:nt]
    # Impact-average over a full pitch: wire +k at impacts [0, p/2] together
    # with wire -k (the mirror image).  Trapezoid weights over the half pitch.
    w = np.ones(len(r1.impact))
    w[[0, -1]] = 0.5
    w /= w.sum()
    offs = list(r1.offsets)

    def avg(c, k):
        return 0.5 * (np.tensordot(w, c[offs.index(k)], axes=(0, 0))
                      + np.tensordot(w, c[offs.index(-k)], axes=(0, 0)))

    s1, s2 = shaped(c1, 0.1), shaped(c2, 0.1)
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 6.0), sharex=True)
    ks = [0, 5, 10]
    rel = {}
    for ip, p in enumerate("uvw"):
        for jk, k in enumerate(ks):
            a1, a2 = avg(s1[ip], k), avg(s2[ip], k)
            ax = axs[ip, jk]
            ax.plot(t, a2, color=SERIES[0], label=f"{n2} wires")
            ax.plot(t, a1, color=SERIES[1], ls="--", label=f"{n1} wires")
            if jk == 0:
                ax.set_ylabel(f"{p.upper()}: shaped current [e/$\\mu$s]")
            if ip == 0:
                ax.set_title(f"wire offset $\\pm${k}", color=INK)
            if ip == 2:
                ax.set_xlabel("time [$\\mu$s]")
        for k in range(0, n1 // 2 + 1):
            a1, a2 = avg(s1[ip], k), avg(s2[ip], k)
            peak = np.abs(a2).max()
            rel[p, k] = dict(rms=float(np.sqrt(np.mean((a1 - a2) ** 2)) / peak),
                             max=float(np.abs(a1 - a2).max() / peak),
                             peak_ratio=float(np.abs(a1).max() / peak),
                             peak=float(peak))
    axs[0, 0].legend(fontsize=7)
    for ax in axs.flat:
        ax.set_xlim(0, t[-1])
    fig.tight_layout()
    fig.savefig(out / "sym-response.pdf")

    # Difference against wire offset.
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for p in "uvw":
        kk = np.arange(0, n1 // 2 + 1)
        ax.semilogy(kk, [100 * rel[p, k]["max"] for k in kk], "o-", color=WIRE[p], ms=4,
                    label=p.upper())
    ax.set_xlabel("wire offset $|k|$")
    ax.set_ylabel(f"max $|\\Delta|$ / peak, %  ({n1} vs {n2} wires)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "sym-offset.pdf")
    names = {0: "Zero", 5: "Five", 8: "Eight", 9: "Nine", 10: "Ten"}
    for p in "uvw":
        for k, nm in names.items():
            lines += [macro(f"syResp{p.upper()}{nm}", sig(100 * rel[p, k]["max"], 2)),
                      macro(f"syRespRatio{p.upper()}{nm}", f"{rel[p, k]['peak_ratio']:.2f}"),
                      macro(f"syRespPeak{p.upper()}{nm}", sig(rel[p, k]["peak"] / rel[p, 0]["peak"], 2))]
    (out / "symmetry.json").write_text(json.dumps({f"{p}{k}": v for (p, k), v in rel.items()}, indent=1))

    # ---- drift cell: one pitch against three ---------------------------------
    cells = {}
    for n in (1, 3):
        cfg, geom, model, sol = T.load(str(rd / f"sym/drift-cell{n}.pt"), a.device)
        cells[n] = model
    dev = next(cells[1].parameters()).device
    dtc = next(cells[1].parameters()).dtype
    gx = np.linspace(-0.5 * PITCH, 0.5 * PITCH, 101)
    gy = np.linspace(-4.5, 30.0, 400)
    XX, YY = np.meshgrid(gx, gy)
    xy = np.column_stack((XX.ravel(), YY.ravel()))
    r = np.min([np.hypot(xy[:, 0], xy[:, 1] - yc) for yc in (0.0, 4.71, 9.42, 14.13)], axis=0)
    xy = xy[r > 0.2]
    full = {n: phi(cells[n], xy, dev, dtc) for n in cells}
    base = {n: phi(cells[n].baseline, xy, dev, dtc) for n in cells}
    lines += [macro("syCellBasisDiff", sig(np.abs(base[1] - base[3]).max() * 1e3, 2)),
              macro("syCellFullDiff", sig(np.abs(full[1] - full[3]).max() * 1e3, 2)),
              macro("syCellFullRms", sig(np.sqrt(np.mean((full[1] - full[3]) ** 2)) * 1e3, 2))]
    j1 = json.loads((rd / "sym/drift-cell1.json").read_text())
    j3 = json.loads((rd / "sym/drift-cell3.json").read_text())
    lines += [macro("syCellOneWire", sig(1e3 * j1["wires"]["all"]["full"]["rms"], 3)),
              macro("syCellThreeWire", sig(1e3 * j3["wires"]["all"]["full"]["rms"], 3)),
              macro("syCellOneWireBc", sig(1e3 * j1["wires"]["all"]["basis"]["rms"], 3)),
              macro("syCellThreeWireBc", sig(1e3 * j3["wires"]["all"]["basis"]["rms"], 3))]
    # ---- convergence with the cell size (basis only) --------------------------
    conv = sorted(rd.glob("sym/converge-*.npz"))
    if conv:
        fig, axs = plt.subplots(1, len(conv), figsize=(7.2, 2.7), sharey=True, squeeze=False)
        for ax, f in zip(axs[0], conv):
            plane = f.stem.split("-")[1]
            z = np.load(f)
            ns = sorted(int(k[3:]) for k in z.files if k.startswith("phi"))
            ref = z[f"phi{ns[-1]}"]
            iy = list(z["y"]).index(100.0)
            for i, n in enumerate(ns[:-1]):
                d = np.abs(z[f"phi{n}"][iy] - ref[iy])
                ax.semilogy(z["x"] / PITCH, d, color=SERIES[i], label=f"{n} wires")
                for k in (5, 10):
                    j = int(np.argmin(np.abs(z["x"] - k * PITCH)))
                    lines.append(macro(f"syConv{plane.upper()}N{WORD[n]}K{['', '', '', '', '', 'Five', '', '', '', '', 'Ten'][k]}",
                                       sig(d[j] / max(abs(ref[iy][j]), 1e-30) * 100, 2)))
            ax.semilogy(z["x"] / PITCH, np.abs(ref[iy]), color=INK, ls=":", label=f"$|\\phi_{{{ns[-1]}}}|$")
            ax.set_title(f"{plane.upper()} sensing, $y$ = 100 mm", color=INK, fontsize=8.5)
            ax.set_xlabel("$x$ [pitches]")
        axs[0, 0].set_ylabel(f"$|\\phi_N - \\phi_{{{ns[-1]}}}|$")
        axs[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "sym-converge.pdf")
    (out / "symmetry.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
