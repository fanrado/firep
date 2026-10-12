#!/usr/bin/env python3
"""Error table, loss curves and wire-surface errors from runs/err.

    fig_errors.py ERRDIR FIGDIR [--slices N]

Writes FIGDIR/errors.tex (macros: one per table cell), loss.pdf and
wire-error.pdf.  Drift errors are in mV; weighting errors in units of
1e-6 of the sensing wire's unit potential (ppm).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from style import plt, GEOM, GEOM_LABEL, WIRE, INK, MUTED, macro, sig

PROBS = ["drift", "u", "v", "w"]
GNAME = {"aligned": "Aligned", "slice": "Slice", "crossed": "Crossed", "full3d": "Full"}
PNAME = {"drift": "Drift", "u": "U", "v": "V", "w": "W"}


def unit(prob):
    return 1e3 if prob == "drift" else 1e6


def load(d, name):
    """A run's summary; for 2D runs the basis errors are those of the
    least-squares refit (scripts/lsq2d.py), not of the co-trained basis."""
    r = json.loads((d / f"{name}.json").read_text())
    lsq = d / f"{name}.lsq.json"
    if lsq.exists():
        q = json.loads(lsq.read_text())
        for k, v in q["wires"].items():
            r["wires"][k]["trained_basis"] = r["wires"][k]["basis"]
            r["wires"][k]["basis"] = v
        r["coeff_change"] = q["coeff_change"]
    return r


def quad_mean(xs):
    return float(np.sqrt(np.mean(np.square(xs))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("errdir")
    ap.add_argument("figdir")
    ap.add_argument("--slices", type=int, default=8)
    a = ap.parse_args()
    d, out = Path(a.errdir), Path(a.figdir)
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    summary = {}

    for g in ["aligned", "slice", "crossed", "full3d"]:
        for p in PROBS:
            names = [f"slice{k}-{p}" for k in range(a.slices)] if g == "slice" else [f"{g}-{p}"]
            runs = [load(d, n) for n in names]
            u = unit(p)
            bc = [r["wires"]["all"]["basis"]["rms"] for r in runs]
            fu = [r["wires"]["all"]["full"]["rms"] for r in runs]
            bcmax = max(r["wires"]["all"]["basis"]["max"] for r in runs)
            face = [max(r["faces"]["mesh"]["full"]["rms"], r["faces"]["cathode"]["full"]["rms"])
                    for r in runs]
            pde = [r["pde"]["rms_scaled"] for r in runs]
            net = [r["network"]["rms"] for r in runs]
            # worst plane of the basis fit
            planes = [k for k in runs[0]["wires"] if k != "all"]
            worst = max(planes, key=lambda k: quad_mean([r["wires"][k]["basis"]["rms"] for r in runs]))
            worst_rms = quad_mean([r["wires"][worst]["basis"]["rms"] for r in runs])
            row = dict(bc=quad_mean(bc) * u, full=quad_mean(fu) * u, bcmax=bcmax * u,
                       face=quad_mean(face) * u, pde=quad_mean(pde), net=quad_mean(net) * u,
                       worst=worst.upper(), worst_rms=worst_rms * u,
                       bc_spread=(min(bc) * u, max(bc) * u), ncols=runs[0].get("ncols"),
                       nparam=runs[0]["nparam"], wall=float(np.mean([r["wall_s"] for r in runs])))
            summary[f"{g}-{p}"] = row
            k = f"e{GNAME[g]}{PNAME[p]}"
            lines += [macro(k + "Bc", sig(row["bc"])), macro(k + "Full", sig(row["full"])),
                      macro(k + "BcMax", sig(row["bcmax"])), macro(k + "Face", sig(row["face"])),
                      macro(k + "Pde", "$" + sig(row["pde"]) + "$"),
                      macro(k + "Net", sig(row["net"])), macro(k + "Worst", row["worst"]),
                      macro(k + "WorstRms", sig(row["worst_rms"])),
                      macro(k + "Change", f"{100 * (row['full'] / row['bc'] - 1):+.0f}")]
            if g == "slice":
                lines += [macro(k + "BcLo", sig(row["bc_spread"][0])),
                          macro(k + "BcHi", sig(row["bc_spread"][1]))]
    # A few run facts.
    al = load(d, "aligned-drift")
    cc = [load(d, f"{g}-{p}").get("coeff_change", 0.0) for g in ["aligned"] + [f"slice{k}" for k in range(a.slices)] for p in PROBS]
    lines.append(macro("eCoeffChange", "$" + sig(max(cc), 1) + "$"))
    lines += [macro("eNparam", f"{al['nparam']:,}".replace(",", "\\,")),
              macro("eDriftSteps", f"{al['steps']:,}".replace(",", "\\,")),
              macro("eWeightSteps", f"{load(d, 'aligned-w')['steps']:,}".replace(",", "\\,")),
              macro("eSpanDrift", f"{al['span']:.0f}"),
              macro("eDriftWall", f"{summary['aligned-drift']['wall']:.0f}"),
              macro("eWeightWall", f"{summary['aligned-w']['wall']:.0f}"),
              macro("eFullWeightCols", str(summary["full3d-u"]["ncols"])),
              macro("eFullDriftCols", str(summary["full3d-drift"]["ncols"])),
              macro("eCrossedWeightCols", str(summary["crossed-w"]["ncols"]))]
    (out / "errors.tex").write_text("\n".join(lines) + "\n")
    (out / "errors.json").write_text(json.dumps(summary, indent=1))

    # ---- loss curves -------------------------------------------------------
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex="col")
    for col, p in enumerate(["drift", "w"]):
        u = unit(p)
        for g, name in (("aligned", f"aligned-{p}"), ("slice", f"slice0-{p}"),
                        ("crossed", f"crossed-{p}"), ("full3d", f"full3d-{p}")):
            z = np.load(d / f"{name}.npz")
            s = z["hist_step"]
            axs[0, col].loglog(s, z["hist_total"], color=GEOM[g], label=GEOM_LABEL[g])
            axs[0, col].loglog(s, z["hist_pde"], color=GEOM[g], lw=0.8, ls=":")
            rms = z["hist_rms_surface_v"] * u
            axs[1, col].loglog(s, rms, color=GEOM[g], lw=1.0, alpha=0.9)
            bc = load(d, name)["wires"]["all"]["basis"]["rms"] * u
            axs[1, col].axhline(bc, color=GEOM[g], lw=0.8, ls="--")
        axs[0, col].set_title("drift" if p == "drift" else "weighting, W sensing", color=INK)
        axs[0, col].set_ylabel("loss (solid: total, dotted: PDE term)")
        axs[1, col].set_ylabel("RMS wire error, " + ("mV" if p == "drift" else "ppm of unit"))
        axs[1, col].set_xlabel("Adam step")
    axs[0, 0].legend(fontsize=7, loc="lower left")
    axs[1, 0].text(0.02, 0.03, "dashed: $B_c$ alone", transform=axs[1, 0].transAxes,
                   color=MUTED, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "loss.pdf")

    # ---- wire-surface error, aligned cell ------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, p, title in ((axs[0], "drift", "drift: worst wire"),
                         (axs[1], "w", "weighting (W sensing): sensing wire")):
        z = np.load(d / f"aligned-{p}.npz")
        th = np.degrees(z["theta"])
        eb, ef = z["err_basis"], z["err_full"]
        if p == "drift":
            i = int(np.argmax(np.sqrt(np.mean(eb ** 2, axis=1))))
        else:
            planes, xs = z["wire_plane"], z["wire_x"]
            i = int(np.flatnonzero((planes == "w") & (np.abs(xs) < 1e-6))[0])
        u = unit(p)
        name = str(z["wire_plane"][i]).upper()
        ax.plot(th, eb[i] * u, color=INK, label="$B_c$ alone")
        ax.plot(th, ef[i] * u, color=GEOM["aligned"], ls="--", label="$B_c + \\sigma N_\\theta$")
        ax.set_xlabel("angle around the wire $\\theta$ [deg]")
        ax.set_ylabel(f"$\\Phi - V$ on {name} wire, " + ("mV" if p == "drift" else "ppm"))
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_title(title, color=INK)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "wire-error.pdf")


if __name__ == "__main__":
    main()
