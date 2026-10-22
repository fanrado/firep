#!/usr/bin/env python3
"""SBND's cathode-HV runs compared: drift field, speed, where electrons end,
response shapes and the D_L each method extracts.

    fig_runs.py FIGDIR --runs nominal hv80 hv65 hv55 [--rundir runs]

Reads runs/scan/RUN.json (scan.py), runs/landing/RUN.json (landing.py),
runs/garfield/RUN{,-landing}.json.bz2 (garfield_sbnd.py) and the fr.py
responses.  Writes FIGDIR/runs.tex (macros), tab-runs.tex, tab-landing.tex,
runs.pdf (line responses), landing.pdf and runs-dl.pdf.
"""
import argparse
import bz2
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward as F  # noqa: E402
import sbnd  # noqa: E402
from style import plt, SERIES, MUTED, MODEL, MODEL_LABEL, macro  # noqa: E402

RUN_LABEL = {"nominal": "$-$100 kV", "hv80": "$-$80 kV", "hv65": "$-$65 kV", "hv55": "$-$55 kV"}
MNAME = {"aligned": "Aligned", "slices": "Slices", "full3d": "Full", "garfield": "Garfield"}
RNAME = {"nominal": "Hundred", "hv80": "Eighty", "hv65": "SixtyFive", "hv55": "FiftyFive"}
TRUTHS = ["aligned", "slices", "full3d", "garfield"]


def find(rows, **kw):
    out = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    return out[0] if out else None


def sp_run(run):
    """Name of the run's own Garfield response in the scan."""
    return "garfield" if run == "nominal" else "garfrun"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figdir")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--rundir", default="runs")
    a = ap.parse_args()
    fig = Path(a.figdir)
    R = a.rundir
    runs = [r for r in a.runs if r in RUN_LABEL]
    M = []
    info = {}
    for rn in runs:
        run = sbnd.RUNS[rn]
        S = json.loads(Path(f"{R}/scan/{rn}.json").read_text())
        L = json.loads(Path(f"{R}/landing/{rn}.json").read_text())
        gmeta = json.load(bz2.open(f"{R}/garfield/{rn}-landing.json.bz2"))["meta"]
        fr3 = F.load_response(f"{R}/fr/{rn}-full3d.npz")
        E = fr3.bulk_field * 10.0
        v = F.bulk_speed(fr3, F.Transport(), run.temperature)
        gland = Counter(gmeta["landing"].values())
        info[rn] = dict(rows=S["rows"], land=L["models"], gland=gland, ntr=sum(gland.values()),
                        E=E, v=v, kv=-run.cathode / 1e3, dlli=float(sbnd.li_dlong(E / 10.0, 87.0)),
                        gvolts=gmeta["cathode_volts"], L=np.array(S["L"]), dl0=S["dl_true"])
        p = RNAME[rn]
        M += [macro(f"Run{p}Field", f"{E:.1f}"), macro(f"Run{p}Speed", f"{v:.3f}"),
              macro(f"Run{p}GfVolts", f"{-gmeta['cathode_volts'] / 1e3:.2f}"),
              macro(f"Run{p}DLLi", f"{info[rn]['dlli']:.2f}")]
        for m in ("aligned", "slices", "full3d", "gfcell"):
            f = L["models"][m]
            M.append(macro(f"Run{p}Lost{MNAME.get(m, 'Gfcell')}", f"{100 * (f['u'] + f['v']):.2f}"))
            M.append(macro(f"Run{p}LostV{MNAME.get(m, 'Gfcell')}", f"{100 * f['v']:.2f}"))
            M.append(macro(f"Run{p}Mesh{MNAME.get(m, 'Gfcell')}", f"{100 * f['mesh']:.2f}"))
    fields = np.array([info[r]["E"] for r in runs])
    M.append(macro("RunsNtrace", f"{json.loads(Path(f'{R}/landing/{runs[0]}.json').read_text())['n']}"))
    M.append(macro("RunsGfTracks", f"{info[runs[0]]['ntr']}"))

    # ------------------------------------------------------------ responses
    fg, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for i, rn in enumerate(runs):
        c = SERIES[i]
        fr3 = F.load_response(f"{R}/fr/{rn}-full3d.npz")
        gfr = F.load_response("garfield" if rn == "nominal" else f"{R}/garfield/{rn}.json.bz2")
        for fr, ls, lab in ((fr3, "-", "full 3D"), (gfr, "--", "Garfield")):
            cur = F.ensemble(fr)
            t = np.arange(len(cur)) * fr.tick
            ax[0].plot(t, cur, color=c, lw=1.1, ls=ls, label=f"{RUN_LABEL[rn]}, {lab}")
            ek = sbnd.elec_kernel(fr.tick)
            y = np.convolve(cur * fr.tick, ek)
            ty = np.arange(len(y)) * fr.tick
            ax[1].plot(ty - ty[np.argmax(y)], y / y.max(), color=c, lw=1.1, ls=ls)
    ax[0].set_xlim(55, 90)
    ax[0].set_xlabel("time after the response plane [$\\mu$s]")
    ax[0].set_ylabel("line current [e/$\\mu$s]")
    ax[0].set_title("(a) collection line responses", fontsize=9)
    ax[0].legend(fontsize=5.5, ncol=2, loc="upper right")
    ax[1].set_xlim(-5, 8)
    ax[1].set_xlabel("time from peak [$\\mu$s]")
    ax[1].set_ylabel("normalised")
    ax[1].set_title("(b) with electronics", fontsize=9)
    fg.tight_layout()
    fg.savefig(fig / "runs.pdf")

    # ------------------------------------------------------------ landing
    fg, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for m, c, mk in (("full3d", MODEL["full3d"], "o"), ("slices", MODEL["slices"], "s"),
                     ("aligned", MODEL["aligned"], "^"), ("gfcell", MODEL["garfield"], "D")):
        lab = MODEL_LABEL.get(m, "Garfield's cell")
        ax[0].plot(fields, [100 * info[r]["land"][m]["v"] for r in runs], mk + "-", ms=4, color=c, label=lab)
        ax[1].plot(fields, [100 * info[r]["land"][m]["u"] for r in runs], mk + "-", ms=4, color=c, label=lab)
    for k, t in ((0, "(a) electrons ending on V"), (1, "(b) electrons ending on U")):
        ax[k].set_xlabel("drift field [V/cm]")
        ax[k].set_title(t, fontsize=9)
        ax[k].set_ylim(bottom=0)
    ax[0].set_ylabel("fraction [%]")
    ax[0].legend(fontsize=7)
    fg.tight_layout()
    fg.savefig(fig / "landing.pdf")

    Ll = ["\\begin{tabular}{l" + "r" * len(runs) + "}", "\\toprule",
          "cathode & " + " & ".join(RUN_LABEL[r] for r in runs) + " \\\\",
          "drift field [V/cm] & " + " & ".join(f"{info[r]['E']:.1f}" for r in runs) + " \\\\", "\\midrule"]
    for m in ("aligned", "slices", "full3d", "gfcell"):
        lab = MODEL_LABEL.get(m, "Garfield's cell (firep)")
        for k, kl in (("w", "W"), ("v", "V"), ("u", "U"), ("mesh", "mesh")):
            Ll.append(f"{lab}, on {kl} [\\%] & " + " & ".join(f"{100 * info[r]['land'][m][k]:.2f}" for r in runs) + " \\\\")
        Ll.append("\\midrule")
    Ll.append("Garfield, tracks on W & " + " & ".join(f"{info[r]['gland'].get('w', 0)}/{info[r]['ntr']}" for r in runs) + " \\\\")
    Ll += ["\\bottomrule", "\\end{tabular}"]
    (fig / "tab-landing.tex").write_text("\n".join(Ll) + "\n")

    # ------------------------------------------------------------ D_L recovery
    fg, ax = plt.subplots(1, 3, figsize=(7.6, 2.8))
    for t in TRUTHS:
        ax[0].plot(fields, [find(info[r]["rows"], truth=t, method="raw", est="gaus", sp="")["sigma0_sq"] for r in runs],
                   "o-", ms=3.5, color=MODEL[t], label=MODEL_LABEL[t])
    ax[0].set_ylabel("raw Gaussian $\\sigma_0^2$ [$\\mu$s$^2$]")
    ax[0].set_title("(a) intercept, method 1", fontsize=9)
    ax[0].legend(fontsize=6)
    t = "full3d"
    curves = [("method 1, Gaussian", lambda r: find(info[r]["rows"], truth=t, method="raw", est="gaus", sp="")["dl"], SERIES[1], "o-"),
              ("method 1, FWHM", lambda r: find(info[r]["rows"], truth=t, method="raw", est="fwhm", sp="")["dl"], SERIES[4], "s-"),
              ("method 1, RMS", lambda r: find(info[r]["rows"], truth=t, method="raw", est="rms", sp="")["dl"], SERIES[0], "^-"),
              ("method 2, SP nominal Garfield", lambda r: find(info[r]["rows"], truth=t, method="sp", est="gaus", sp="garfield")["dl"], SERIES[2], "D-"),
              ("method 2, SP run's Garfield", lambda r: find(info[r]["rows"], truth=t, method="sp", est="gaus", sp=sp_run(r))["dl"], SERIES[3], "v--")]
    for lab, f, c, st in curves:
        ax[1].plot(fields, [f(r) for r in runs], st, ms=3.5, color=c, label=lab)
    ax[1].axhline(info[runs[0]]["dl0"], color=MUTED, ls=":", lw=1.5)
    ax[1].set_ylabel("fitted $D_L$ [cm$^2$/s]")
    ax[1].set_title("(b) methods 1, 2 (full-3D truth)", fontsize=9)
    ax[1].legend(fontsize=5.5)
    for tt in TRUTHS:
        fr_ = [find(info[r]["rows"], truth=tt, method="fwd-raw", est="gaus", sp="", model="garfield") for r in runs]
        ax[2].plot(fields, [x["dl"] for x in fr_], "o-", ms=3.5, color=MODEL[tt], label=f"{MODEL_LABEL[tt]}, free")
        ax[2].plot(fields, [x["dl_origin"] for x in fr_], "o:", ms=3, mfc="none", color=MODEL[tt])
    ax[2].axhline(info[runs[0]]["dl0"], color=MUTED, ls=":", lw=1.5)
    ax[2].set_ylabel("fitted $D_L$ [cm$^2$/s]")
    ax[2].set_title("(c) method 3, nominal Garfield model", fontsize=9)
    ax[2].legend(fontsize=5.5)
    for k in range(3):
        ax[k].set_xlabel("drift field [V/cm]")
    fg.tight_layout()
    fg.savefig(fig / "runs-dl.pdf")

    # ------------------------------------------------------------ main table
    def row(label, f, fmt="{:.2f}"):
        return f"{label} & " + " & ".join(fmt.format(f(r)) for r in runs) + " \\\\"
    rw = lambda r, **kw: find(info[r]["rows"], **kw)
    Lt = ["\\begin{tabular}{l" + "r" * len(runs) + "}", "\\toprule",
          "cathode & " + " & ".join(RUN_LABEL[r] for r in runs) + " \\\\", "\\midrule",
          row("drift field [V/cm]", lambda r: info[r]["E"], "{:.1f}"),
          row("bulk speed [mm/$\\mu$s]", lambda r: info[r]["v"], "{:.3f}"),
          row("$D_L$ (Li et al.) [cm$^2$/s]", lambda r: info[r]["dlli"]),
          row("Garfield cell cathode [kV]", lambda r: -info[r]["gvolts"] / 1e3),
          "\\midrule"]
    for tt in TRUTHS:
        Lt.append(row(f"$\\sigma_0^2$ raw Gaussian, {MODEL_LABEL[tt]} [$\\mu$s$^2$]",
                      lambda r, tt=tt: rw(r, truth=tt, method="raw", est="gaus", sp="")["sigma0_sq"], "{:.3f}"))
    Lt.append("\\midrule")
    for tt in TRUTHS:
        Lt.append(row(f"M1 Gaussian, {MODEL_LABEL[tt]}", lambda r, tt=tt: rw(r, truth=tt, method="raw", est="gaus", sp="")["dl"]))
    for tt in TRUTHS:
        Lt.append(row(f"M1 FWHM, {MODEL_LABEL[tt]}", lambda r, tt=tt: rw(r, truth=tt, method="raw", est="fwhm", sp="")["dl"]))
    Lt.append("\\midrule")
    for tt in TRUTHS:
        Lt.append(row(f"M2 SP nominal Garfield, {MODEL_LABEL[tt]}",
                      lambda r, tt=tt: rw(r, truth=tt, method="sp", est="gaus", sp="garfield")["dl"]))
    for tt in ("aligned", "slices", "full3d"):
        Lt.append(row(f"M2 SP run's Garfield, {MODEL_LABEL[tt]}",
                      lambda r, tt=tt: rw(r, truth=tt, method="sp", est="gaus", sp=sp_run(r))["dl"]))
    Lt.append("\\midrule")
    for tt in TRUTHS:
        Lt.append(row(f"M3 nominal Garfield, free, {MODEL_LABEL[tt]}",
                      lambda r, tt=tt: rw(r, truth=tt, method="fwd-raw", est="gaus", sp="", model="garfield")["dl"]))
    for tt in TRUTHS:
        Lt.append(row(f"M3 nominal Garfield, origin, {MODEL_LABEL[tt]}",
                      lambda r, tt=tt: rw(r, truth=tt, method="fwd-raw", est="gaus", sp="", model="garfield")["dl_origin"]))
    Lt += ["\\bottomrule", "\\end{tabular}"]
    (fig / "tab-runs.tex").write_text("\n".join(Lt) + "\n")

    # macros for the text: ranges over runs
    def rng(vals, fmt="{:.2f}"):
        a_, b_ = fmt.format(min(vals)), fmt.format(max(vals))
        return a_ if a_ == b_ else f"{a_}--{b_}"
    M += [macro("RunsMOneGaus", rng([rw(r, truth=tt, method="raw", est="gaus", sp="")["dl"] for r in runs for tt in TRUTHS])),
          macro("RunsMOneFwhm", rng([rw(r, truth=tt, method="raw", est="fwhm", sp="")["dl"] for r in runs for tt in TRUTHS])),
          macro("RunsMOneRms", rng([rw(r, truth=tt, method="raw", est="rms", sp="")["dl"] for r in runs for tt in ("aligned", "slices", "full3d")])),
          macro("RunsMTwoNom", rng([rw(r, truth=tt, method="sp", est="gaus", sp="garfield")["dl"] for r in runs for tt in ("aligned", "slices", "full3d")])),
          macro("RunsMTwoNomGarf", rng([rw(r, truth="garfield", method="sp", est="gaus", sp="garfield")["dl"] for r in runs])),
          macro("RunsMTwoRun", rng([rw(r, truth=tt, method="sp", est="gaus", sp=sp_run(r))["dl"] for r in runs for tt in ("aligned", "slices", "full3d")])),
          macro("RunsMThreeFree", rng([rw(r, truth=tt, method="fwd-raw", est="gaus", sp="", model="garfield")["dl"] for r in runs for tt in TRUTHS])),
          macro("RunsMThreeOrigin", rng([rw(r, truth=tt, method="fwd-raw", est="gaus", sp="", model="garfield")["dl_origin"] for r in runs for tt in ("aligned", "slices", "full3d")], "{:.1f}")),
          macro("RunsSzSpread", rng([max(rw(r, truth=tt, method="raw", est="gaus", sp="")["sigma0_sq"] for tt in TRUTHS)
                                     - min(rw(r, truth=tt, method="raw", est="gaus", sp="")["sigma0_sq"] for tt in TRUTHS) for r in runs], "{:.2f}")),
          macro("RunsSzChangeFull", f"{rw(runs[-1], truth='full3d', method='raw', est='gaus', sp='')['sigma0_sq'] - rw(runs[0], truth='full3d', method='raw', est='gaus', sp='')['sigma0_sq']:+.3f}"),
          macro("RunsSzChangeAligned", f"{rw(runs[-1], truth='aligned', method='raw', est='gaus', sp='')['sigma0_sq'] - rw(runs[0], truth='aligned', method='raw', est='gaus', sp='')['sigma0_sq']:+.2f}"),
          macro("RunsMOneGausGarfHigh", f"{rw(runs[0], truth='garfield', method='raw', est='gaus', sp='')['dl']:.2f}"),
          macro("RunsMOneGausGarfLow", f"{rw(runs[-1], truth='garfield', method='raw', est='gaus', sp='')['dl']:.2f}"),
          macro("RunsMOneFwhmGarfHigh", f"{rw(runs[0], truth='garfield', method='raw', est='fwhm', sp='')['dl']:.2f}"),
          macro("RunsMOneFwhmGarfLow", f"{rw(runs[-1], truth='garfield', method='raw', est='fwhm', sp='')['dl']:.2f}"),
          macro("RunsMOneGausFullHigh", f"{rw(runs[0], truth='full3d', method='raw', est='gaus', sp='')['dl']:.2f}"),
          macro("RunsMOneGausFullLow", f"{rw(runs[-1], truth='full3d', method='raw', est='gaus', sp='')['dl']:.2f}"),
          macro("RunsMThreeOriginGarfLow", f"{rw(runs[-1], truth='garfield', method='fwd-raw', est='gaus', sp='', model='garfield')['dl_origin']:.2f}"),
          macro("RunsMThreeOriginFullHigh", f"{rw(runs[0], truth='full3d', method='fwd-raw', est='gaus', sp='', model='garfield')['dl_origin']:.2f}"),
          macro("RunsMThreeOriginFullLow", f"{rw(runs[-1], truth='full3d', method='fwd-raw', est='gaus', sp='', model='garfield')['dl_origin']:.2f}"),
          macro("RunsMTwoNomGarfLow", f"{rw(runs[-1], truth='garfield', method='sp', est='gaus', sp='garfield')['dl']:.2f}"),
          macro("RunsSzChangeGarfield", f"{rw(runs[-1], truth='garfield', method='raw', est='gaus', sp='')['sigma0_sq'] - rw(runs[0], truth='garfield', method='raw', est='gaus', sp='')['sigma0_sq']:+.3f}")]
    (fig / "runs.tex").write_text("\n".join(M) + "\n")
    print("\n".join(Lt))
    print("\n".join(Ll))
    print("\n".join(M))


if __name__ == "__main__":
    main()
