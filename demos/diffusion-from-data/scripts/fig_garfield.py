#!/usr/bin/env python3
"""Garfield's SBND response against firep solving the same cell, and
against firep's model of the real detector.

    fig_garfield.py PROVENANCE.json FIGDIR [--frdir runs/fr]

Writes FIGDIR/garfield.tex (macros), tab-garfield.tex, garfield.pdf.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward as F  # noqa: E402
import sbnd  # noqa: E402
from style import plt, SERIES, MUTED, MODEL, macro  # noqa: E402

SPEEDS = [("89k", "89 K table"), ("87.7k", "87.7 K table"), ("89.6k", "89.6 K table"),
          ("walkowiak", "Walkowiak 88.4 K")]
E_PER_NS_PER_UA = 1e-6 / 1.602176634e-19 * 1e-9


def stats(cur, dt):
    ek = sbnd.elec_kernel(dt)
    y = np.convolve(cur * dt, ek)
    t = np.arange(len(y)) * dt
    tc = np.arange(len(cur)) * dt
    return dict(charge=float(cur.sum() * dt), tpeak=float(tc[np.argmax(cur)]),
                rms=F.width_rms(t, y, 8, 12), gaus=F.width_gaus(t, y), fwhm=F.width_fwhm(t, y),
                early=float(cur[tc < tc[np.argmax(cur)] - 5.0].sum() * dt))


def six_point(fr):
    """Line response with Garfield's sampling: 6 impacts 0..0.5 pitch, trapezoid."""
    w = np.array([0.5, 1, 1, 1, 1, 0.5])
    w = w / w.sum()
    idx = [int(np.argmin(np.abs(fr.u - x))) for x in (0.0, 0.1, 0.2, 0.3, 0.4)]
    idx.append(int(np.argmin(np.abs(np.abs(fr.u) - 0.5))))
    tot = fr.cur[:, 0].sum(axis=1)
    return (w[:, None] * tot[idx]).sum(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("provenance")
    ap.add_argument("figdir")
    ap.add_argument("--frdir", default="runs/fr")
    a = ap.parse_args()
    fig = Path(a.figdir)
    prov = json.loads(Path(a.provenance).read_text())
    d22 = prov["decks"]["2022 sbnd_run (cell_sbnd_run.gar)"]
    d16 = prov["decks"]["2016 sbnd (cell_sbnd.gar)"]
    M = [macro("GfScale", f"{d22['Y']['scale']:.2f}"),
         macro("GfNorm", f"{E_PER_NS_PER_UA / d22['Y']['scale']:.3f}"),
         macro("GfWorst", "\\ensuremath{" + f"{max(d22[p]['worst'] for p in 'UVY'):.0e}"
               .replace("e-", "\\times10^{-") + "}}"),
         macro("GfOldMatched", f"{d16['Y']['matched']}"),
         macro("GfSpeed", f"{prov['wct_meta']['speed'] * 1e3:.2f}")]

    gar = F.GarfieldResponse()
    rows = [("Garfield (garfield-sbnd-v1)", stats(gar.line_cur, gar.tick))]
    curves = {}
    for n, lab in SPEEDS:
        fr = F.FieldResponse(f"{a.frdir}/gfgeom-aligned-{n}.npz")
        rows.append((f"firep, Garfield cell, {lab}", stats(F.ensemble(fr), fr.tick)))
        rows.append((f"\\quad same, Garfield's 6 impacts", stats(six_point(fr), fr.tick)))
        curves[n] = (F.ensemble(fr), fr.tick)
    nom = F.FieldResponse(f"{a.frdir}/nominal-aligned.npz")
    rows.append(("firep, SBND model (aligned 2D)", stats(F.ensemble(nom), nom.tick)))

    L = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
         "response & charge & peak [$\\mu$s] & early & RMS & Gauss & FWHM \\\\", "\\midrule"]
    for lab, s in rows:
        L.append(f"{lab} & {s['charge']:.3f} & {s['tpeak']:.2f} & {s['early']:.4f} & {s['rms']:.3f} & "
                 f"{s['gaus']:.3f} & {s['fwhm']:.3f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (fig / "tab-garfield.tex").write_text("\n".join(L) + "\n")
    g, f89 = rows[0][1], rows[1][1]
    f89six = rows[2][1]
    s_nom = rows[-1][1]
    dt87 = [s for lab, s in rows if lab.endswith("87.7 K table")][0]["tpeak"] - g["tpeak"]
    dt896 = [s for lab, s in rows if lab.endswith("89.6 K table")][0]["tpeak"] - g["tpeak"]
    M += [macro("GfPeakDiff", f"{f89['tpeak'] - g['tpeak']:.1f}"),
          macro("GfPeakDiffLow", f"{dt87:.1f}"), macro("GfPeakDiffHigh", f"{dt896:.1f}"),
          macro("GfGaus", f"{g['gaus']:.3f}"), macro("GfGausFirep", f"{f89six['gaus']:.3f}"),
          macro("GfFwhm", f"{g['fwhm']:.3f}"), macro("GfFwhmFirep", f"{f89six['fwhm']:.3f}"),
          macro("GfRms", f"{g['rms']:.3f}"), macro("GfRmsFirep", f"{f89['rms']:.3f}"),
          macro("GfRmsFirepSix", f"{f89six['rms']:.3f}"),
          macro("GfEarly", f"{100 * g['early']:.1f}"), macro("GfEarlyFirep", f"{100 * f89['early']:.1f}"),
          macro("GfEarlyNominal", f"{100 * s_nom['early']:.2f}")]

    fg, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    tg = np.arange(len(gar.line_cur)) * gar.tick
    for k, (cur, dt, lab, c, lw) in enumerate((
            (gar.line_cur, gar.tick, "Garfield (garfield-sbnd-v1)", MODEL["garfield"], 1.6),
            (curves["89k"][0], curves["89k"][1], "firep, same cell, 89 K table", SERIES[1], 1.1),
            (F.ensemble(nom), nom.tick, "firep, SBND model", MODEL["aligned"], 1.1))):
        t = np.arange(len(cur)) * dt
        ax[0].plot(t, cur, color=c, lw=lw, label=lab)
        ax[1].plot(t, np.abs(cur), color=c, lw=lw, label=lab)
    ax[0].set_xlim(56, 66)
    ax[0].set_xlabel("time after the response plane [$\\mu$s]")
    ax[0].set_ylabel("W line current [e/$\\mu$s]")
    ax[0].set_title("(a) near arrival", fontsize=9)
    ax[0].legend(fontsize=6.5, loc="upper left")
    ax[1].set_yscale("log")
    ax[1].set_ylim(1e-5, 3)
    ax[1].set_xlim(0, 70)
    ax[1].set_xlabel("time after the response plane [$\\mu$s]")
    ax[1].set_ylabel("|current| [e/$\\mu$s]")
    ax[1].set_title("(b) slow induction before arrival", fontsize=9)
    fg.tight_layout()
    fg.savefig(fig / "garfield.pdf")
    (fig / "garfield.tex").write_text("\n".join(M) + "\n")
    print("\n".join(L))
    print("\n".join(M))


if __name__ == "__main__":
    main()
