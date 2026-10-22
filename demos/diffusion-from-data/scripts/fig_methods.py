#!/usr/bin/env python3
"""Figures, tables and macros for the three analysis methods.

    fig_methods.py SCAN.json FIGDIR [--frdir runs/fr] [--prefix PFX]

Writes FIGDIR/{PFX}methods.tex (macros), {PFX}tab-m12.tex,
{PFX}tab-m3.tex, {PFX}sigma2.pdf, {PFX}m3-table.pdf and
{PFX}track-height.pdf.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward as F  # noqa: E402
import sbnd  # noqa: E402
from style import plt, MODEL, MODEL_LABEL, INK, MUTED, SERIES, macro  # noqa: E402

MNAME = {"aligned": "Aligned", "slices": "Slices", "full3d": "Full", "garfield": "Garfield"}
EST_LABEL = {"rms": "RMS", "gaus": "Gaussian fit", "fwhm": "FWHM/2.355"}
SHORT = {"aligned": "aligned", "slices": "slices", "full3d": "3D", "garfield": "Garfield"}
EST_COLOR = {"rms": SERIES[0], "gaus": SERIES[1], "fwhm": SERIES[4]}


def find(rows, **kw):
    out = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    if len(out) != 1:
        raise KeyError(f"{kw}: {len(out)} rows")
    return out[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("figdir")
    ap.add_argument("--frdir", default="runs/fr")
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    S = json.loads(Path(a.scan).read_text())
    rows = S["rows"]
    fig = Path(a.figdir)
    pfx = a.prefix
    truths, sps = S["truths"], S["sps"]
    dl0 = S["dl_true"]
    L = np.array(S["L"])
    M = [macro("DLtrue", f"{dl0:.1f}"), macro("DTtrue", f"{S['dt_true']:.1f}"),
         macro("Lmin", f"{L[0]:.0f}"), macro("Lmax", f"{L[-1]:.0f}"), macro("NL", f"{len(L)}")]

    # ---------------- sigma^2 vs drift time --------------------------------
    fg, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    tr0 = "full3d"
    v = find(rows, truth=tr0, method="raw", est="rms", sp="")["v"]
    td = (L - sbnd.RESPONSE_PLANE) / v
    line = 2 * dl0 * sbnd.CM2S * td / v ** 2
    for est in ("rms", "gaus", "fwhm"):
        r = find(rows, truth=tr0, method="raw", est=est, sp="")
        s2 = np.array(r["s2"])
        ax[0].plot(td, s2 - s2[0], "o", ms=3, color=EST_COLOR[est], label=f"{EST_LABEL[est]} ({r['dl']:.2f})")
    for est in ("gaus", "rms"):
        r = find(rows, truth=tr0, method="sp", est=est, sp="garfield")
        s2 = np.array(r["s2"])
        ax[1].plot(td, s2 - s2[0], "o", ms=3, color=EST_COLOR[est], label=f"{EST_LABEL[est]} ({r['dl']:.2f})")
    for k in (0, 1):
        ax[k].plot(td, line - line[0], color=MUTED, lw=1, ls="--", label=f"truth ($D_L$ = {dl0:g})")
        ax[k].set_xlabel("$t_d$ [$\\mu$s]")
        ax[k].legend(fontsize=6.5, loc="upper left")
    ax[0].set_ylabel("$\\sigma^2(t_d) - \\sigma^2(t_{d,0})$ [$\\mu$s$^2$]")
    ax[0].set_title("(a) method 1: raw ADC", fontsize=9)
    ax[1].set_title("(b) method 2: deconvolved", fontsize=9)
    for tname in truths:
        r = find(rows, truth=tname, method="raw", est="gaus", sp="")
        ax[2].plot(td, r["s2"], "o-", ms=2.5, lw=1, color=MODEL[tname], label=MODEL_LABEL[tname])
    ax[2].set_xlabel("$t_d$ [$\\mu$s]")
    ax[2].set_ylabel("$\\sigma^2$ [$\\mu$s$^2$]")
    ax[2].set_title("(c) raw Gaussian-fit width", fontsize=9)
    ax[2].legend(fontsize=6.5, loc="upper left")
    fg.tight_layout()
    fg.savefig(fig / f"{pfx}sigma2.pdf")
    M += [macro("SigDiffMax", f"{line[-1]:.3f}"), macro("TdMax", f"{td[-1]:.0f}"),
          macro("Vscan", f"{v:.3f}")]

    # ---------------- methods 1 and 2 table --------------------------------
    hdr = " & ".join(SHORT[t] for t in truths)
    lines = ["\\begin{tabular}{ll" + "r" * len(truths) + "}", "\\toprule",
             f"method & width & {hdr} \\\\", "\\midrule"]
    for est in ("rms", "gaus", "fwhm"):
        vals = [find(rows, truth=t, method="raw", est=est, sp="") for t in truths]
        lines.append(f"1: raw & {EST_LABEL[est]} & " + " & ".join(f"{r['dl']:.2f}" for r in vals) + " \\\\")
    lines.append("\\midrule")
    for s in sps:
        for est in ("gaus", "rms"):
            vals = [find(rows, truth=t, method="sp", est=est, sp=s) for t in truths]
            lines.append(f"2: SP {SHORT[s]} & {EST_LABEL[est]} & "
                         + " & ".join(f"{r['dl']:.2f}" for r in vals) + " \\\\")
    lines.append("\\midrule")
    vals = [find(rows, truth=t, method="raw", est="rms", sp="") for t in truths]
    lines.append("$\\sigma_0^2$ [$\\mu$s$^2$] & raw RMS & " + " & ".join(f"{r['sigma0_sq']:.3f}" for r in vals) + " \\\\")
    vals = [find(rows, truth=t, method="raw", est="gaus", sp="") for t in truths]
    lines.append("$\\sigma_0^2$ [$\\mu$s$^2$] & raw Gaussian & " + " & ".join(f"{r['sigma0_sq']:.3f}" for r in vals) + " \\\\")
    vals = [find(rows, truth=t, method="sp", est="gaus", sp="garfield") for t in truths]
    lines.append("$\\sigma_0^2$ [$\\mu$s$^2$] & SP Garfield, Gaussian & " + " & ".join(f"{r['sigma0_sq']:.3f}" for r in vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (fig / f"{pfx}tab-m12.tex").write_text("\n".join(lines) + "\n")
    for t in truths:
        for est in ("rms", "gaus", "fwhm"):
            r = find(rows, truth=t, method="raw", est=est, sp="")
            M.append(macro(f"Raw{est.capitalize()}{MNAME[t]}", f"{r['dl']:.2f}"))
            M.append(macro(f"RawSz{est.capitalize()}{MNAME[t]}", f"{r['sigma0_sq']:.3f}"))
        for s in sps:
            for est in ("gaus", "rms"):
                r = find(rows, truth=t, method="sp", est=est, sp=s)
                M.append(macro(f"Sp{MNAME[s]}{est.capitalize()}{MNAME[t]}", f"{r['dl']:.2f}"))

    # ---------------- method 3 matrix ---------------------------------------
    def m3(meth, est, sp):
        tab = ["\\begin{tabular}{l" + "rr" * len(sps) + "}", "\\toprule",
               "truth $\\downarrow$ / model $\\rightarrow$ & "
               + " & ".join(f"\\multicolumn{{2}}{{c}}{{{MODEL_LABEL[b]}}}" for b in sps) + " \\\\",
               " & " + " & ".join("free & origin" for _ in sps) + " \\\\", "\\midrule"]
        for t in truths:
            cells = []
            for b in sps:
                r = find(rows, truth=t, method=meth, est=est, sp=sp, model=b)
                cells += [f"{r['dl']:.2f}", f"{r['dl_origin']:.2f}"]
            tab.append(f"{MODEL_LABEL[t]} & " + " & ".join(cells) + " \\\\")
        tab += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(tab)
    (fig / f"{pfx}tab-m3raw.tex").write_text(m3("fwd-raw", "gaus", "") + "\n")
    (fig / f"{pfx}tab-m3sp.tex").write_text(m3("fwd-sp", "gaus", "garfield") + "\n")
    # extremes for the text
    orig = [find(rows, truth=t, method="fwd-raw", est="gaus", sp="", model=b)["dl_origin"]
            for t in truths for b in sps if t != b]
    free = [find(rows, truth=t, method="fwd-raw", est="gaus", sp="", model=b)["dl"]
            for t in truths for b in sps if t != b]
    M += [macro("MthreeOriginMin", f"{min(orig):.1f}"), macro("MthreeOriginMax", f"{max(orig):.1f}"),
          macro("MthreeFreeMin", f"{min(free):.2f}"), macro("MthreeFreeMax", f"{max(free):.2f}")]

    # ---------------- lessons: what an SP-response mismatch does ------------
    # shifts relative to the matched case (SP response = truth), for truths
    # that also appear as SP responses; intercept shift as a fraction of the
    # full-drift diffusion signal
    def shifts(est, pairs):
        ds0, ddl = [], []
        for t, sp_ in pairs:
            r = find(rows, truth=t, method="sp", est=est, sp=sp_)
            m = find(rows, truth=t, method="sp", est=est, sp=t)
            ds0.append(abs(r["sigma0_sq"] - m["sigma0_sq"]) / line[-1])
            ddl.append(abs(r["dl"] / dl0 - 1))
        return ds0, ddl
    firep_sp = [m for m in sps if m != "garfield" and m in truths]
    gar_pairs = [(t, sp_) for t in truths for sp_ in sps
                 if t in sps and t != sp_ and ("garfield" in (t, sp_))]
    fir_pairs = [(t, sp_) for t in firep_sp for sp_ in firep_sp if t != sp_]
    def pct(lo, hi, nd=0):
        a, b = f"{100 * lo:.{nd}f}", f"{100 * hi:.{nd}f}"
        return a if a == b else f"{a}--{b}"
    for est, key in (("gaus", "Gaus"), ("rms", "Rms")):
        ds0, ddl = shifts(est, gar_pairs)
        M += [macro(f"LessonGarfSz{key}", pct(min(ds0), max(ds0))),
              macro(f"LessonGarfDL{key}", pct(min(ddl), max(ddl), 1))]
        ds0, ddl = shifts(est, fir_pairs)
        M += [macro(f"LessonFirepSz{key}", pct(min(ds0), max(ds0))),
              macro(f"LessonFirepDL{key}", pct(min(ddl), max(ddl), 1))]

    # ---------------- per-track: height along the Y wire ------------------
    T = S["temperature"]
    tr = F.Transport(d_long=dl0, d_tran=S["dt_true"])
    MODELS4 = ("aligned", "slices", "full3d", "garfield")
    R4 = {m: F.load_response("garfield" if m == "garfield" else f"{a.frdir}/nominal-{m}.npz")
          for m in MODELS4}
    PH4 = np.linspace(0, 0.5, 4, endpoint=False)
    ZREF = R4["full3d"].z

    def height_curve(fr, Lx, est):
        """Squared width against track height (flat for 2D responses)."""
        zs = fr.z if getattr(fr, "nz", 1) > 1 else ZREF[:1]
        out = []
        for z0 in zs:
            w = []
            for ph in PH4:
                _, _, ta, aa = F.waveform(fr, Lx, tr, T, z0=z0, phase=ph)
                w.append(est(ta, aa) ** 2)
            out.append(np.mean(w))
        out = np.array(out)
        if len(out) == 1:
            return ZREF, np.full(len(ZREF), out[0])
        return fr.z, out

    fg, ax = plt.subplots(1, 3, figsize=(7.6, 2.7))
    for k, Lx in enumerate((200.0, 2000.0)):
        for m in MODELS4:
            zz, ws = height_curve(R4[m], Lx, F.width_gaus)
            ax[k].plot(zz / sbnd.PERIOD, ws, color=MODEL[m], lw=1.3, label=MODEL_LABEL[m])
            if m == "full3d" or m == "slices":
                key = {200: "Short", 2000: "Long"}[int(Lx)]
                M.append(macro(f"HeightSpread{key}{MNAME[m]}", f"{ws.max() - ws.min():.3f}"))
            M.append(macro(f"HeightMean{ {200: 'Short', 2000: 'Long'}[int(Lx)] }{MNAME[m]}", f"{ws.mean():.3f}"))
        ax[k].set_xlabel("track height $z/P$")
        ax[k].set_title(f"({'ab'[k]}) one track, L = {Lx:.0f} mm", fontsize=9)
    ax[0].set_ylabel("raw Gaussian $\\sigma^2$ [$\\mu$s$^2$]")
    ax[0].legend(fontsize=6, loc="lower right")
    # D_L from a fit using tracks at one height only (raw RMS: exact when
    # heights are averaged, so this isolates the height effect)
    ax[2].axhline(dl0, color=MUTED, ls=":", lw=2.5, alpha=0.6, label="truth", zorder=1)
    for m in MODELS4:
        fr = R4[m]
        zs = fr.z[:: max(1, fr.nz // 8)] if getattr(fr, "nz", 1) > 1 else ZREF[:1]
        dls = []
        for z0 in zs:
            s2 = []
            for Lx in L:
                w = []
                for ph in PH4:
                    _, _, ta, aa = F.waveform(fr, Lx, tr, T, z0=z0, phase=ph)
                    w.append(F.width_rms(ta, aa) ** 2)
                s2.append(np.mean(w))
            p = np.polyfit(td, s2, 1)
            dls.append(p[0] * v ** 2 / 2 / sbnd.CM2S)
        if len(dls) == 1:
            ax[2].axhline(dls[0], color=MODEL[m], lw=1.3, ls="--", label=MODEL_LABEL[m], zorder=3)
        else:
            ax[2].plot(zs / sbnd.PERIOD, dls, "o-", ms=3, color=MODEL[m], lw=1.1, label=MODEL_LABEL[m])
        M += [macro(f"HeightDLMin{MNAME[m]}", f"{min(dls):.2f}"),
              macro(f"HeightDLMax{MNAME[m]}", f"{max(dls):.2f}")]
        if m == "full3d":
            M += [macro("HeightDLMin", f"{min(dls):.2f}"), macro("HeightDLMax", f"{max(dls):.2f}")]
    ax[2].set_xlabel("track height $z/P$")
    ax[2].set_ylabel("fitted $D_L$ [cm$^2$/s] (raw RMS)")
    ax[2].set_title("(c) fit at one height", fontsize=9)
    fg.tight_layout()
    fg.savefig(fig / f"{pfx}track-height.pdf")

    # ---------------- pulse shapes across models at short drift -------------
    LS = 200.0
    sp = R4["garfield"]
    phases5 = np.arange(5) * 0.1            # interleave SP outputs to 0.1 us

    def centroid(t, y, before=8.0, after=12.0):
        ip = int(np.argmax(y))
        sel = (t >= t[ip] - before) & (t <= t[ip] + after)
        return float((t[sel] * y[sel]).sum() / y[sel].sum())

    shapes = {}
    rows_sh = []
    for m in MODELS4:
        fr = R4[m]
        t, y, _, _ = F.waveform_ens(fr, LS, tr, T, phase=0.0)
        tq, qq = [], []
        for ph in phases5:
            _, _, ta, aa = F.waveform_ens(fr, LS, tr, T, phase=ph)
            q = F.deconvolve(aa, sp)
            tq.append(ta)
            qq.append(q)
        tq, qq = np.concatenate(tq), np.concatenate(qq)
        o = np.argsort(tq)
        tq, qq = tq[o], qq[o]
        craw, csp = centroid(t, y), centroid(tq, qq)
        shapes[m] = (t - craw, y / y.max(), tq - csp, qq / qq.max(), craw, csp)
        wr = {k: [] for k in ("rms", "gaus", "fwhm")}
        wq = {k: [] for k in ("rms", "gaus", "fwhm")}
        for ph in np.linspace(0, 0.5, 8, endpoint=False):
            _, _, ta, aa = F.waveform_ens(fr, LS, tr, T, phase=ph)
            q = F.deconvolve(aa, sp)
            for k in wr:
                wr[k].append(F.ESTIMATORS[k](ta, aa))
                wq[k].append(F.ESTIMATORS[k](ta, q))
        rows_sh.append((m, craw, csp, {k: float(np.mean(v)) for k, v in wr.items()},
                        {k: float(np.mean(v)) for k, v in wq.items()}))

    fg, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex="col",
                          gridspec_kw=dict(height_ratios=[2, 1]))
    ref = shapes["garfield"]
    for m in MODELS4:
        tr_, yr, tq_, yq, _, _ = shapes[m]
        ax[0, 0].plot(tr_, yr, color=MODEL[m], lw=1.3, label=MODEL_LABEL[m])
        ax[0, 1].plot(tq_, yq, color=MODEL[m], lw=1.3, label=MODEL_LABEL[m])
        ax[1, 0].plot(tr_, 100 * (yr - np.interp(tr_, ref[0], ref[1])), color=MODEL[m], lw=1.2)
        ax[1, 1].plot(tq_, 100 * (yq - np.interp(tq_, ref[2], ref[3])), color=MODEL[m], lw=1.2)
    ax[0, 0].set_xlim(-6, 9)
    ax[0, 1].set_xlim(-6, 6)
    ax[0, 0].set_ylabel("normalised to peak")
    ax[1, 0].set_ylabel("minus Garfield [% of peak]")
    ax[0, 0].set_title(f"(a) raw ADC, L = {LS:.0f} mm", fontsize=9)
    ax[0, 1].set_title("(b) deconvolved (Garfield response)", fontsize=9)
    ax[0, 0].legend(fontsize=6.5, loc="upper right")
    for k in (0, 1):
        ax[1, k].set_xlabel("time from centroid [$\\mu$s]")
        ax[1, k].axhline(0, color=MUTED, lw=0.6)
    fg.tight_layout()
    fg.savefig(fig / f"{pfx}shapes.pdf")
    g = [r for r in rows_sh if r[0] == "garfield"][0]
    Lsh = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
           " & \\multicolumn{2}{c}{centroid $-$ Garfield [$\\mu$s]} & \\multicolumn{3}{c}{raw width [$\\mu$s]}"
           " & \\multicolumn{2}{c}{SP width [$\\mu$s]} \\\\",
           "model & raw & SP & RMS & Gauss & FWHM & Gauss & FWHM \\\\", "\\midrule"]
    for m, craw, csp, wr, wq in rows_sh:
        Lsh.append(f"{MODEL_LABEL[m]} & {craw - g[1]:+.2f} & {csp - g[2]:+.2f} & {wr['rms']:.3f} & "
                   f"{wr['gaus']:.3f} & {wr['fwhm']:.3f} & {wq['gaus']:.3f} & {wq['fwhm']:.3f} \\\\")
        M += [macro(f"ShapeRawGaus{MNAME[m]}", f"{wr['gaus']:.3f}"),
              macro(f"ShapeRawFwhm{MNAME[m]}", f"{wr['fwhm']:.3f}"),
              macro(f"ShapeSpGaus{MNAME[m]}", f"{wq['gaus']:.3f}"),
              macro(f"ShapeShift{MNAME[m]}", f"{craw - g[1]:+.2f}")]
    Lsh += ["\\bottomrule", "\\end{tabular}"]
    (fig / f"{pfx}tab-shapes.tex").write_text("\n".join(Lsh) + "\n")
    dr = max(np.max(np.abs(shapes[m][1] - np.interp(shapes[m][0], ref[0], ref[1]))) for m in MODELS4[:3])
    dq = max(np.max(np.abs(shapes[m][3] - np.interp(shapes[m][2], ref[2], ref[3]))) for m in MODELS4[:3])
    M += [macro("ShapeRawDiff", f"{100 * dr:.0f}"), macro("ShapeSpDiff", f"{100 * dq:.0f}")]

    (fig / f"{pfx}methods.tex").write_text("\n".join(M) + "\n")
    print("\n".join(M))


if __name__ == "__main__":
    main()
