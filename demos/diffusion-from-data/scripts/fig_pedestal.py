#!/usr/bin/env python3
"""Where Garfield's slow pedestal comes from: the grounded cathode of the
weighting problem and the +-10-wire truncation of the response file.

    fig_pedestal.py FIGDIR [--frdir runs/fr]

For a horizontal track the line response sees the weighting potential
summed over all wires, Phi(y), at the electron's height y.  From the firep
solutions it is the sum of the Shockley-Ramo charge over one Bloch
supercell (fr.py), averaged over start positions.  From a Wire-Cell
response file it is reconstructed from the stored (truncated, +-10 wire)
line current: Phi_21(t) = 1 - int_t^inf I dt.

Writes FIGDIR/pedestal.pdf and pedestal.tex (macros).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward as F  # noqa: E402
import sbnd  # noqa: E402
from style import plt, MODEL, SERIES, MUTED, INK, macro  # noqa: E402


def plane_potential(path):
    """Mean over start positions of (summed charge, height) against time."""
    d = np.load(path)
    Q = d["Q"].astype(float).sum(axis=1)            # (n, nt): whole-plane potential
    y = d["y"].astype(float)
    ok = d["label"] == "w"
    return d["time"], Q[ok].mean(axis=0), y[ok].mean(axis=0)


def linear_part(y, phi, lo=20.0, hi=90.0):
    """Fit phi = a + b y over [lo, hi] mm: leakage a, grounded distance -a/b."""
    sel = (y > lo) & (y < hi)
    b, a = np.polyfit(y[sel], phi[sel], 1)
    return a, b, -a / b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figdir")
    ap.add_argument("--frdir", default="runs/fr")
    a = ap.parse_args()
    fig = Path(a.figdir)
    t_n, phi_n, y_n = plane_potential(f"{a.frdir}/nominal-aligned.npz")
    t_g, phi_g, y_g = plane_potential(f"{a.frdir}/gfgeom-aligned-89k.npz")
    an, bn, Hn = linear_part(y_n, phi_n)
    ag, bg, Hg = linear_part(y_g, phi_g)

    # Garfield's stored (21-region) line current -> potential vs time
    gar = F.GarfieldResponse()
    I = gar.line_cur
    tq = np.arange(len(I)) * gar.tick
    phi21 = 1.0 - (np.cumsum(I[::-1])[::-1] * gar.tick)
    # map Garfield time to height with firep's path in the same cell, aligned
    # on the arrival (the current peak), which differs by a few tenths of a us
    shift = tq[np.argmax(I)] - t_g[np.argmax(np.gradient(phi_g))]
    y21 = np.interp(tq - shift, t_g, y_g)
    sel21 = (tq - shift >= 0) & (y21 > 0.3)

    fg, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    yy = np.linspace(0, 100, 50)
    for (y, phi, A, B, H, c, lab) in ((y_n, phi_n, an, bn, Hn, MODEL["aligned"], "SBND, cathode at 2016 mm"),
                                       (y_g, phi_g, ag, bg, Hg, SERIES[1], "Garfield cell, cathode at 204 mm")):
        sel = y > 0.2
        ax[0].plot(y[sel], phi[sel], color=c, lw=1.5, label=lab)
        ax[0].plot(yy, A + B * yy, color=c, lw=0.8, ls="--")
    ax[0].set_xlim(0, 100)
    ax[0].set_ylim(0, 0.06)
    ax[0].set_xlabel("electron height above W [mm]")
    ax[0].set_ylabel("weighting potential summed over wires")
    ax[0].set_title("(a) the grounded cathode", fontsize=9)
    ax[0].legend(fontsize=6.5, loc="upper right")
    ax[0].text(60, 0.004, "dashed: straight-line fit, 20--90 mm", fontsize=6.5, color=MUTED, ha="center")

    sel = y_g > 0.2
    ax[1].plot(y_g[sel], phi_g[sel], color=SERIES[1], lw=1.5, label="whole plane (firep)")
    ax[1].plot(y21[sel21], phi21[sel21], color=MODEL["garfield"], lw=1.5, label="$\\pm10$ wires (garfield-sbnd-v1)")
    ax[1].set_xlim(0, 100)
    ax[1].set_ylim(0, 0.06)
    ax[1].set_xlabel("electron height above W [mm]")
    ax[1].set_title("(b) Garfield's cell: the truncation", fontsize=9)
    ax[1].legend(fontsize=6.5, loc="upper right")
    fg.tight_layout()
    fg.savefig(fig / "pedestal.pdf")

    p21_100 = float(np.interp(100.0, y21[sel21][::-1], phi21[sel21][::-1]))
    pg_100 = float(np.interp(100.0, y_g[::-1], phi_g[::-1]))
    pn_100 = float(np.interp(100.0, y_n[::-1], phi_n[::-1]))
    M = [macro("PedLeakNominal", f"{an:.4f}"), macro("PedLeakGarfCell", f"{ag:.4f}"),
         macro("PedHNominal", f"{Hn:.0f}"), macro("PedHGarfCell", f"{Hg:.0f}"),
         macro("PedPhiNominal", f"{pn_100:.4f}"), macro("PedPhiGarfCell", f"{pg_100:.4f}"),
         macro("PedPhiTrunc", f"{p21_100:.4f}"),
         macro("PedRatio", f"{bg / bn:.0f}")]
    (fig / "pedestal.tex").write_text("\n".join(M) + "\n")
    print("\n".join(M))


if __name__ == "__main__":
    main()
