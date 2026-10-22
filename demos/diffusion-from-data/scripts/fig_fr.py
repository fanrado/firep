#!/usr/bin/env python3
"""Figures and macros on the detector model and its field responses.

    fig_fr.py FIGDIR --run NAME [--frdir runs/fr]

Writes FIGDIR/RUN-fr.tex (macros), RUN-line-response.pdf,
RUN-wire-charge.pdf and RUN-velocity.pdf.  Macros carry the run name as a
prefix (letters only), except for the nominal run.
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
from style import plt, MODEL, MODEL_LABEL, MODELS, INK, MUTED, SERIES, macro  # noqa: E402


def letters(s):
    return "".join(c for c in s if c.isalpha())


MNAME = {"aligned": "Aligned", "slices": "Slices", "full3d": "Full", "garfield": "Garfield"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figdir")
    ap.add_argument("--run", default="nominal")
    ap.add_argument("--frdir", default="runs/fr")
    a = ap.parse_args()
    run = sbnd.RUNS[a.run]
    pfx = f"{a.run}-"
    mp = "" if a.run == "nominal" else letters(a.run).capitalize()
    fig = Path(a.figdir)
    fig.mkdir(parents=True, exist_ok=True)
    T = run.temperature
    R = {m: F.load_response(f"{a.frdir}/{a.run}-{m}.npz") for m in MODELS[:3]}
    if a.run == "nominal":
        R["garfield"] = F.load_response("garfield")
    M = []

    # --- bias / transparency (firep's 1D plane-average model) -------------
    from firep import bias as B
    sol = B.solve(sbnd.load_config(run))
    gaps = {g.name: g.field for g in sol.gaps}
    eu = gaps["cathode-u"]
    M += [macro(f"{mp}Edrift", f"{eu:.1f}"),
          macro(f"{mp}Euv", f"{gaps['u-v']:.0f}"), macro(f"{mp}Evw", f"{gaps['v-w']:.0f}"),
          macro(f"{mp}Ewm", f"{abs(gaps['w-ground']):.0f}"),
          macro(f"{mp}RatioU", f"{gaps['u-v'] / eu:.3f}"),
          macro(f"{mp}RatioV", f"{gaps['v-w'] / gaps['u-v']:.3f}"),
          macro(f"{mp}RatioNeed", f"{(1 + 2 * math.pi * sbnd.RADIUS / sbnd.PITCH) / (1 - 2 * math.pi * sbnd.RADIUS / sbnd.PITCH):.3f}"),
          macro(f"{mp}Cathode", f"{-run.cathode / 1e3:.0f}")]
    v_bulk = float(sbnd.run_speed(run, eu / 10.0))
    M += [macro(f"{mp}Vbulk", f"{v_bulk:.3f}"),
          macro(f"{mp}DLLi", f"{float(sbnd.li_dlong(eu / 10.0, 87.0)):.2f}")]

    # --- landing, pre-response-plane charge, transit ---------------------
    for m in MODELS[:3]:
        meta = R[m].meta
        land = meta["landing"]
        name = MNAME[m]
        M += [macro(f"{mp}LandW{name}", f"{100 * land.get('w', 0):.2f}"),
              macro(f"{mp}LandV{name}", f"{100 * land.get('v', 0):.2f}"),
              macro(f"{mp}LandU{name}", f"{100 * land.get('u', 0):.2f}")]
    pre = 1.0 - R["aligned"].meta["ramo_w_mean"]
    M += [macro(f"{mp}PreCharge", f"{100 * pre:.1f}")]
    tl = np.load(f"{a.frdir}/{a.run}-full3d.npz")["tland"]
    M += [macro(f"{mp}Transit", f"{np.median(tl):.1f}"),
          macro(f"{mp}TransitSpread", f"{np.percentile(tl, 95) - np.percentile(tl, 5):.1f}")]

    # --- line responses ----------------------------------------------------
    fg, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for m, fr in R.items():
        cur = F.ensemble(fr)
        t = np.arange(len(cur)) * fr.tick
        ax[0].plot(t, cur, color=MODEL[m], lw=1.2, label=MODEL_LABEL[m])
        ek = sbnd.elec_kernel(fr.tick)
        y = np.convolve(cur * fr.tick, ek)[: len(cur) + len(ek)]
        ty = np.arange(len(y)) * fr.tick
        ax[1].plot(ty, y, color=MODEL[m], lw=1.2, label=MODEL_LABEL[m])
        w = F.width_rms(ty, y, 8, 12)
        M.append(macro(f"{mp}SigFR{MNAME[m]}", f"{w:.3f}"))
    ax[0].set_xlim(54, 66)
    ax[0].set_xlabel("time after leaving the response plane [$\\mu$s]")
    ax[0].set_ylabel("current [e/$\\mu$s per e/pitch]")
    ax[0].set_title("(a) collection line response", fontsize=9)
    ax[0].legend(fontsize=7, loc="upper left")
    ax[1].set_xlim(54, 75)
    ax[1].set_xlabel("time [$\\mu$s]")
    ax[1].set_ylabel("ADC per e/pitch")
    ax[1].set_title("(b) with SBND electronics, no diffusion", fontsize=9)
    fg.tight_layout()
    fg.savefig(fig / f"{pfx}line-response.pdf")

    # --- per-wire charge from a line at fixed height ---------------------
    fg, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for m in ("slices", "full3d"):
        fr = R[m]
        q = fr.line.sum(axis=-1) * fr.tick
        zz = fr.z / sbnd.PERIOD
        ax[0].plot(zz, q / q.mean(), "o-", ms=3, color=MODEL[m], label=MODEL_LABEL[m] + " (wire 0)")
        ax[0].plot(zz, np.roll(q, -fr.nz // 2) / q.mean(), "o--", ms=2.5, lw=1, color=MODEL[m],
                   alpha=0.6, label=MODEL_LABEL[m] + " (wire 1)")
        M.append(macro(f"{mp}WireMod{MNAME[m]}",
                       f"{100 * (q.max() - q.min()) / (q.max() + q.min()):.0f}"))
        # washout by transverse diffusion
        Ls = np.linspace(100, 2000, 60)
        amp = []
        for L in Ls:
            td = (L - 100) / v_bulk
            sz = math.sqrt(2 * 8.8 * sbnd.CM2S * td)
            qs = np.array([(fr.line_at(z0, sz)).sum() * fr.tick for z0 in fr.z])
            amp.append((qs.max() - qs.min()) / (qs.max() + qs.min()))
        ax[1].plot(Ls, 100 * np.array(amp), color=MODEL[m], label=MODEL_LABEL[m])
    ax[0].set_xlabel("track height $z/P$ along the W wire ($P$ = 3.46 mm)")
    ax[0].set_ylabel("charge / mean")
    ax[0].set_title("(a) at the response plane", fontsize=9)
    ax[0].legend(fontsize=6.5)
    ax[1].set_xlabel("drift distance $L$ [mm]  ($D_T$ = 8.8 cm$^2$/s)")
    ax[1].set_ylabel("even/odd modulation [%]")
    ax[1].set_title("(b) washed out by transverse diffusion", fontsize=9)
    ax[1].set_yscale("log")
    ax[1].legend(fontsize=7)
    fg.tight_layout()
    fg.savefig(fig / f"{pfx}wire-charge.pdf")

    # --- velocity along the paths ------------------------------------------
    fg, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
    fr = R["full3d"]
    E = fr.emag.reshape(-1, fr.emag.shape[-1])
    yy = fr.y.reshape(-1, fr.y.shape[-1])
    alive = np.isfinite(E)
    v = np.where(alive, sbnd.run_speed(run, np.nan_to_num(E)), np.nan)
    t = np.arange(E.shape[-1]) * fr.tick
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        vm = np.nanmean(v, axis=0)
    lo, hi = np.nanpercentile(v, 10, axis=0), np.nanpercentile(v, 90, axis=0)
    frac = alive.mean(axis=0)
    ok = frac > 0.05
    ax[0].fill_between(t[ok], lo[ok], hi[ok], color=SERIES[2], alpha=0.2, lw=0, label="10-90% of paths")
    ax[0].plot(t[ok], vm[ok], color=SERIES[2], label="mean over live paths")
    ax[0].axhline(v_bulk, color=MUTED, lw=0.8, ls="--")
    ax[0].text(2, v_bulk * 1.05, f"bulk {v_bulk:.3f} mm/$\\mu$s", color=MUTED, fontsize=7)
    ax[0].set_xlim(0, 66)
    ax[0].set_xlabel("time after the response plane [$\\mu$s]")
    ax[0].set_ylabel("speed [mm/$\\mu$s]")
    ax[0].set_title("(a) speed vs time", fontsize=9)
    ax[0].legend(fontsize=6.5, loc="upper left")
    # speed against height above the Y plane
    yb = np.geomspace(0.1, 100, 41)
    yc = np.sqrt(yb[1:] * yb[:-1])
    vy = [np.nanmean(v[alive & (yy >= a0) & (yy < b0)]) if np.any(alive & (yy >= a0) & (yy < b0))
          else np.nan for a0, b0 in zip(yb[:-1], yb[1:])]
    ax[1].plot(yc, vy, "o-", ms=2.5, color=SERIES[2])
    ax[1].axhline(v_bulk, color=MUTED, lw=0.8, ls="--")
    for nm, yp in (("W", 0.0), ("V", 3.0), ("U", 6.0)):
        if yp > 0:
            ax[1].axvline(yp, color=MUTED, lw=0.6, ls=":")
            ax[1].text(yp * 1.05, 0.95 * np.nanmax(vy), nm, color=MUTED, fontsize=7)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("height above the W plane [mm]")
    ax[1].set_ylabel("mean speed [mm/$\\mu$s]")
    ax[1].set_title("(b) speed vs height", fontsize=9)
    # cumulative in-cell time variance per path vs naive constant-speed
    scale = 4.0 / float(sbnd.li_dlong(fr.bulk_field))
    dl = sbnd.li_dlong(np.nan_to_num(E)) * scale * sbnd.CM2S
    rate = np.where(alive, 2 * dl / np.maximum(np.nan_to_num(v), 1e-9) ** 2, 0.0)
    cum = np.cumsum(rate, axis=1) * fr.tick
    naive = 2 * 4.0 * sbnd.CM2S * t / v_bulk ** 2
    ax[2].plot(t, cum.mean(axis=0), color=SERIES[2], label="paths, $D_L(E)$, $v(E)$")
    ax[2].plot(t, naive, color=MUTED, ls="--", lw=1, label="bulk $D_L$, $v$")
    ax[2].set_xlim(0, 66)
    ax[2].set_xlabel("time after the response plane [$\\mu$s]")
    ax[2].set_ylabel("time variance [$\\mu$s$^2$]")
    ax[2].set_title("(c) in-cell $\\sigma_t^2$ ($D_L$ = 4)", fontsize=9)
    ax[2].legend(fontsize=6.5)
    fg.tight_layout()
    fg.savefig(fig / f"{pfx}velocity.pdf")
    tot = cum[:, -1]
    M += [macro(f"{mp}InCellVar", f"{tot.mean():.4f}"),
          macro(f"{mp}InCellVarNaive", f"{2 * 4.0 * sbnd.CM2S * (100 / v_bulk) / v_bulk ** 2:.4f}"),
          macro(f"{mp}InCellVarSpread", f"{tot.std():.4f}")]
    # where the speed departs from bulk: height at which mean speed is +10%
    ym = np.nanmean(np.where(alive, yy, np.nan), axis=0)
    i10 = np.argmax(vm > 1.1 * v_bulk)
    M += [macro(f"{mp}FastHeight", f"{ym[i10]:.1f}"), macro(f"{mp}FastTime", f"{t[i10]:.1f}")]

    (fig / f"{pfx}fr.tex").write_text("\n".join(M) + "\n")
    print("\n".join(M))


if __name__ == "__main__":
    main()
