#!/usr/bin/env python3
"""Figures and macros of the CRP2 study (crp2_case.py outputs).

    fig_crp2.py RUNDIR FIGDIR

Writes FIGDIR/crp2-transparency.pdf (landing against V_W), crp2-maps.pdf
(where each start point's electron ends), crp2-resp-vw.pdf and
crp2-resp-e.pdf (impact-averaged responses of strips 0 and +-1 of each
view), crp2-resp-impact.pdf (W collection by impact position) and crp2.tex
(macros and the rows of the summary table).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from style import plt, SERIES, INK, MUTED, WIRE, macro, sig

VW = [1000, 100, 10]
EF = [450, 500, 733]
MODELS = {"fr4": "3D FR4", "nofr4": "3D uniform"}
VIEWS = ("u", "v", "w")
DEST = ["w", "v", "u", "shield", "fr4", "stalled"]
DLAB = {"w": "W", "v": "V", "u": "U", "shield": "shield", "fr4": "hole wall", "stalled": "stalled"}
WORD = {1000: "Thousand", 100: "Hundred", 10: "Ten", 450: "FourFifty", 500: "FiveHundred", 733: "SevenThreeThree"}
MW = {"fr4": "Fr", "nofr4": "Uni"}


def load(rd, m, vw, e):
    f = rd / "crp2" / f"{m}-vw{vw}-e{e}.npz"
    return np.load(f, allow_pickle=True) if f.exists() else None


def avg(z, v):
    """Impact-averaged current (2K+1, nt): all electrons equally weighted."""
    c, n = z[f"{v}_current"], z[f"{v}_count"]
    return np.tensordot(n / n.sum(), c, (0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("figdir")
    a = ap.parse_args()
    rd, out = Path(a.rundir), Path(a.figdir)
    L, rows = [], []

    # -- transparency against V_W --------------------------------------------
    fig, axx = plt.subplots(2, 3, figsize=(7.2, 5.0))
    axs = axx[0]
    for m, ls in (("fr4", "-"), ("nofr4", "--")):
        for i, e in enumerate(EF):
            f = rd / "crp2" / f"scan-{m}-e{e}.json"
            if not f.exists():
                continue
            s = json.loads(f.read_text())["scan"]
            vw = np.array([r["vw"] for r in s])
            for ax, d in zip(axs, ("w", "v", "fr4")):
                ax.plot(np.maximum(vw, 1), [r["landing"].get(d, 0.0) for r in s], ls, color=SERIES[i], marker="o",
                        ms=2.5, lw=1, label=f"{e} V/cm, {MODELS[m]}" if d == "w" else None)
            if m == "fr4" and e == 500:
                for r in s:
                    if r["vw"] in (10, 100, 1000):
                        L.append(macro(f"csW{WORD[int(r['vw'])]}", f"{r['landing'].get('w', 0):.1f}"))
                first = next((r["vw"] for r in s if r["landing"].get("w", 0) >= 99.0), None)
                L.append(macro("csWnine", "--" if first is None else f"{first:g}"))
    for ax, d in zip(axs, ("on W", "on V", "on FR4")):
        ax.set_xscale("log")
        ax.set_title(f"uncharged: ending {d} [%]", fontsize=8.5, color=INK)
    axs[0].legend(fontsize=5.5)
    # charged boards (chargeup.py scans at h_scan)
    cd = rd / "charge" / "scan"
    for m, ls in (("fr4", "-"), ("lar", "--")):
        for i, e in enumerate(EF):
            rows = []
            for f in cd.glob(f"{m}-e{e}-vw*.json"):
                j = json.loads(f.read_text())
                rows.append((j["vw"], j["landing_after"], j["landing_before"]))
            if not rows:
                continue
            rows.sort()
            vw = np.array([r_[0] for r_ in rows])
            for ax, d in zip(axx[1], ("w", "v", "u")):
                ax.plot(np.maximum(vw, 1), [r_[1].get(d, 0.0) for r_ in rows], ls, color=SERIES[i], marker="s",
                        ms=2.5, lw=1, label=f"{e} V/cm, {'3D FR4' if m == 'fr4' else '3D uniform'}" if d == "w" else None)
            if m == "fr4" and e == 500:
                for v_, la, lb in rows:
                    if v_ in (10, 100, 300, 1000):
                        tag = {10: "Ten", 100: "Hundred", 300: "ThreeHundred", 1000: "Thousand"}[int(v_)]
                        L += [macro(f"csCW{tag}", f"{la.get('w', 0):.1f}"), macro(f"csCV{tag}", f"{la.get('v', 0):.1f}"),
                              macro(f"csCBW{tag}", f"{lb.get('w', 0):.1f}"), macro(f"csCBBoard{tag}", f"{lb.get('fr4', 0):.1f}")]
                first = next((v_ for v_, la, lb in rows if la.get("w", 0) >= 99.0), None)
                L.append(macro("csCWnine", "--" if first is None else f"{first:g}"))
    for ax, d in zip(axx[1], ("on W", "on V", "on U")):
        ax.set_xscale("log")
        ax.set_xlabel("$V_W$ [V] (0 plotted at 1)")
        ax.set_title(f"charged up: ending {d} [%]", fontsize=8.5, color=INK)
    axx[1, 0].legend(fontsize=5.5)
    fig.tight_layout()
    fig.savefig(out / "crp2-transparency.pdf")

    # -- where each drift path ends ------------------------------------------
    fig, axm = plt.subplots(2, 3, figsize=(7.2, 4.0), sharey=True, sharex=True)
    col = {"w": SERIES[1], "v": SERIES[0], "u": SERIES[2], "shield": MUTED, "fr4": "black", "stalled": SERIES[4]}
    seen = set()
    for row, (src, title) in enumerate(((lambda vw: load(rd, "fr4", vw, 500), "uncharged"),
                                        (lambda vw: (np.load(rd / "charge" / f"fr4-vw{vw}-e500.npz", allow_pickle=True)
                                                     if (rd / "charge" / f"fr4-vw{vw}-e500.npz").exists() else None),
                                         "charged up"))):
        for ax, vw in zip(axm[row], VW):
            z = src(vw)
            if z is None:
                continue
            st, lab = z["start"], z["label"]
            for d in DEST:
                k = lab == d
                if k.any():
                    ax.scatter(st[k, 0], st[k, 2], s=2.0, color=col[d], label=DLAB[d] if d not in seen else None,
                               lw=0)
                    seen.add(d)
            ax.set_aspect("equal")
            ax.set_title(f"{title}, $V_W$ = {vw} V", fontsize=8, color=INK)
            if row == 1:
                ax.set_xlabel("start $x$ [mm]")
        axm[row, 0].set_ylabel("start $z$ [mm]")
    fig.legend(fontsize=6, markerscale=3, loc="center right")
    fig.tight_layout(rect=(0, 0, 0.88, 1))
    fig.savefig(out / "crp2-maps.pdf")

    # -- responses ------------------------------------------------------------
    def resp_fig(cases, fname, align):
        fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4))
        for i, (m, vw, e, lab) in enumerate(cases):
            z = load(rd, m, vw, e)
            if z is None:
                continue
            t = z["t"]
            K = (z["w_current"].shape[0] - 1) // 2
            t0 = np.median(z["time"][z["label"] == "w"]) if align and (z["label"] == "w").any() else 0.0
            for col_, v in enumerate(VIEWS):
                r = avg(z, v)
                axs[0, col_].plot(t - t0, r[K], color=SERIES[i], lw=1, label=lab)
                axs[1, col_].plot(t - t0, 0.5 * (r[K - 1] + r[K + 1]), color=SERIES[i], lw=1)
        for col_, v in enumerate(VIEWS):
            for row in (0, 1):
                ax = axs[row, col_]
                ax.set_xlim(*((-8, 3) if align else (50, 75)))
                ax.axhline(0, color=MUTED, lw=0.5)
            axs[0, col_].set_title(f"{v.upper()}, strip 0", fontsize=8.5, color=INK)
            axs[1, col_].set_title(f"{v.upper()}, strips $\\pm1$", fontsize=8.5, color=INK)
            axs[1, col_].set_xlabel("time" + (" from median W arrival" if align else "") + " [$\\mu$s]")
        axs[0, 0].set_ylabel("current [e/$\\mu$s]")
        axs[1, 0].set_ylabel("current [e/$\\mu$s]")
        axs[0, 0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out / fname)

    resp_fig([("fr4", vw, 500, f"$V_W$ = {vw} V") for vw in VW], "crp2-resp-vw.pdf", False)
    resp_fig([("fr4", 1000, e, f"{e} V/cm") for e in EF], "crp2-resp-e.pdf", True)

    # W collection strip by impact position, FR4 model, 500 V/cm
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=False)
    for ax, vw in zip(axs, VW):
        z = load(rd, "fr4", vw, 500)
        if z is None:
            continue
        t = z["t"]
        K = (z["w_current"].shape[0] - 1) // 2
        c = z["w_current"][K]
        ed = z["w_edges"]
        nb = c.shape[0]
        cmap = plt.get_cmap("viridis")
        for b in range(nb // 2, nb):        # bins from the strip centre outward
            ax.plot(t, c[b], color=cmap((b - nb // 2) / max(nb // 2 - 1, 1)), lw=0.8,
                    label=f"{0.5 * (ed[b] + ed[b + 1]):+.2f} mm")
        ax.set_xlim(52, 68)
        ax.set_title(f"W strip 0, $V_W$ = {vw} V", fontsize=8.5, color=INK)
        ax.set_xlabel("time [$\\mu$s]")
    axs[0].set_ylabel("current [e/$\\mu$s]")
    axs[0].legend(fontsize=5.5, title="impact", title_fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "crp2-resp-impact.pdf")

    # -- summary tables and macros -------------------------------------------
    def table(prefix, mac, label=lambda m: MODELS[m]):
        rows = []
        for m in ("fr4", "nofr4"):
            for vw in VW:
                for e in EF:
                    f = rd / "crp2" / f"{prefix}{m}-vw{vw}-e{e}.npz"
                    z = np.load(f, allow_pickle=True) if f.exists() else None
                    if z is None:
                        continue
                    s = json.loads(str(z["summary"]))
                    fr = s["landing"]
                    K = (z["w_current"].shape[0] - 1) // 2
                    dt = float(z["t"][1] - z["t"][0])
                    rw, rv, ru = avg(z, "w"), avg(z, "v"), avg(z, "u")
                    qw = float(rw[K].sum() * dt)
                    tq = s["time_w_q"]
                    qv, qu = float(rv[K].sum() * dt), float(ru[K].sum() * dt)
                    cells = [label(m), f"{vw}", f"{e}"] + [f"{fr.get(d, 0.0):.1f}" for d in ("w", "v", "u", "fr4")] + [
                        f"{qw:.2f}", f"{qv:.2f}", f"{qu:.2f}", f"{rw[K].max():.2f}", f"{rv[K].min():.2f}",
                        f"{ru[K].max():.2f}", f"{tq[1]:.1f}" if tq else "--"]
                    cells = [c.replace("-0.00", "0.00") if c == "-0.00" else c for c in cells]
                    rows.append(" & ".join(cells) + " \\\\")
                    tag = f"{mac}{MW[m]}{WORD[vw]}{WORD[e]}"
                    L.extend([macro(f"{tag}W", f"{fr.get('w', 0.0):.1f}"), macro(f"{tag}V", f"{fr.get('v', 0.0):.1f}"),
                          macro(f"{tag}Wall", f"{fr.get('fr4', 0.0):.1f}"), macro(f"{tag}Qw", f"{qw:.3f}"),
                          macro(f"{tag}Tw", f"{tq[1]:.1f}" if tq else "--"),
                          macro(f"{tag}Pw", f"{rw[K].max():.2f}"), macro(f"{tag}PvPos", f"{rv[K].max():.2f}"),
                          macro(f"{tag}PvNeg", f"{rv[K].min():.2f}"), macro(f"{tag}PuPos", f"{ru[K].max():.2f}"),
                          macro(f"{tag}PuNeg", f"{ru[K].min():.2f}"),
                          macro(f"{tag}Qv", f"{qv:.2f}"), macro(f"{tag}Qu", f"{qu:.2f}"),
                          macro(f"{tag}U", f"{fr.get('u', 0.0):.1f}")])
                rows.append("\\midrule") if vw != VW[-1] else None
            rows.append("\\midrule") if m == "fr4" else None
        return rows

    rows = table("", "cr")
    L.append("\\newcommand{\\crRows}{" + "\n".join(rows) + "}")
    rows = table("charged-", "ccr")
    L.append("\\newcommand{\\crRowsCharged}{" + "\n".join(rows) + "}")
    # the CRP2 history: nominal, then 10 V, then 100 V, charge kept
    for v_ in (10, 100):
        f = rd / "charge" / f"fr4-hist-vw{v_}.json"
        if f.exists():
            j = json.loads(f.read_text())
            tag = {10: "Ten", 100: "Hundred"}[v_]
            for d in ("w", "v", "u", "fr4"):
                L.append(macro(f"chHist{tag}{'Board' if d == 'fr4' else d.upper()}",
                               f"{j['landing_after'].get(d, 0.0):.1f}"))

    # charge-up: cost, resolution check and the deposited charge in electrons
    E0 = 8.8541878128e-12 * 1e-3 / 1.602176634e-19     # electrons per (eps0 V mm)
    cells = 6 * 2.55 * 3 * (2 * 2.55 / 3 ** 0.5)          # drift-cell area [mm^2]
    js = [json.loads(f.read_text()) for f in sorted((rd / "charge").glob("*-vw*-e*.json"))
          if not f.name.startswith("check")]
    if js:
        L += [macro("chRoundsMin", str(min(j["rounds"] for j in js))),
              macro("chRoundsMax", str(max(j["rounds"] for j in js))),
              macro("chMinMin", f"{min(j['wall_s'] for j in js) / 60:.0f}"),
              macro("chMinMax", f"{max(j['wall_s'] for j in js) / 60:.0f}")]
    for vw, tag in ((1000, "Thousand"), (100, "Hundred"), (10, "Ten")):
        f = rd / "charge" / f"fr4-vw{vw}-e500.json"
        if f.exists():
            j = json.loads(f.read_text())
            L.append(macro(f"chQ{tag}", sig(-j["q_total"] * E0 / cells, 2)))
            L.append(macro(f"chBefore{tag}", f"{j['landing_before'].get('fr4', 0.0):.1f}"))
    f = rd / "charge" / "check-fr4-vw100-e500-h0.05.json"
    if f.exists():
        j = json.loads(f.read_text())
        la, lb = j["landing_after"], j["landing_before"]
        L += [macro("chkW", f"{la.get('w', 0):.1f}"), macro("chkV", f"{la.get('v', 0):.1f}"),
              macro("chkBoardBefore", f"{lb.get('fr4', 0):.1f}"), macro("chkRounds", str(j["rounds"])),
              macro("chkMin", f"{j['wall_s'] / 60:.0f}"), macro("chkQ", sig(-j["q_total"] * E0 / cells, 2))]
    # the charged state as a (repelling) normal-field condition: margin study
    ZW = {"m0": "MZero", "m1": "MOne", "m2": "MTwo", "m5": "MFive", "m0h05": "MZeroFine", "m2h05": "MTwoFine"}
    for v, tag in ZW.items():
        f = rd / "charge" / "znf" / f"fr4-vw100-e500-{v}.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        la = j["landing_after"]
        L += [macro(f"zn{tag}W", f"{la.get('w', 0):.1f}"), macro(f"zn{tag}V", f"{la.get('v', 0):.1f}"),
              macro(f"zn{tag}Board", f"{la.get('fr4', 0):.1f}"), macro(f"zn{tag}Rounds", str(j["rounds"])),
              macro(f"zn{tag}Sec", f"{j['wall_s']:.0f}"), macro(f"zn{tag}Min", f"{j['wall_s'] / 60:.1f}"),
              macro(f"zn{tag}Q", sig(-j["q_total"] * E0 / cells, 2))]
    (out / "crp2.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
