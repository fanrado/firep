#!/usr/bin/env python3
"""Error tables, training curves and the edge profile of the copper error.

    fig_errors.py RUNDIR FIGDIR [--slices 8] [--device cuda:0]

Reads RUNDIR/sol/*.json (basis), RUNDIR/siren/*.json (+ network) and
RUNDIR/conv.json (convergence and validation).  Writes FIGDIR/errors.tex
(one macro per table cell), loss.pdf, edge.pdf, convergence.pdf.  Drift
errors in mV; weighting errors in ppm of the sensing strip's potential.
"""
import argparse
import math
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import plt, SERIES, INK, MUTED, macro, sig, nominor  # noqa: E402

PROBS = ["drift", "u", "v", "w"]
GN = {"slots": "Slots", "slice": "Slice", "nofr4": "Uni", "fr4": "Fr"}
PN = {"drift": "Drift", "u": "U", "v": "V", "w": "W"}
GEOMC = {"slots": SERIES[0], "slice": SERIES[1], "nofr4": SERIES[2], "fr4": SERIES[3]}


def unit(p):
    return 1e3 if p == "drift" else 1e6


def qmean(xs):
    return float(np.sqrt(np.mean(np.square(xs))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("figdir")
    ap.add_argument("--slices", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    rd, out = Path(a.rundir), Path(a.figdir)
    L = []
    summary = {}
    for g in ("slots", "slice", "nofr4"):
        for p in PROBS:
            names = [f"slice{k}-{p}" for k in range(a.slices)] if g == "slice" else [f"{g}-{p}"]
            sols = [json.loads((rd / "sol" / f"{n}.json").read_text()) for n in names]
            sirs = [json.loads((rd / "siren" / f"{n}.json").read_text()) for n in names]
            u = unit(p)
            E = [s["errors"]["all"] for s in sols]
            row = dict(node=qmean([e["node_rms"] for e in E]) * u, nodemax=max(e["node_max"] for e in E) * u,
                       interior=qmean([e["interior_rms"] for e in E]) * u,
                       off=qmean([e["offgrid_rms"] for e in E]) * u,
                       offint=qmean([e["offgrid_interior_rms"] for e in E]) * u,
                       offintmax=max(e["offgrid_interior_max"] for e in E) * u,
                       full=qmean([s["full"]["node_rms"] for s in sirs]) * u,
                       fullint=qmean([s["full"]["interior_rms"] for s in sirs]) * u,
                       net=qmean([s["network"]["rms"] for s in sirs]) * u,
                       pde=qmean([s["pde"]["rms_scaled"] for s in sirs]),
                       unknowns=sols[0]["unknowns"], grid=sols[0]["grid"], fit=float(np.mean([s["fit_s"] for s in sols])),
                       iters=int(np.mean([s["iterations"] for s in sols])), h=sols[0]["h"], H=sols[0]["H"],
                       wall=float(np.mean([s["wall_s"] for s in sirs])))
            summary[f"{g}-{p}"] = row
            k = f"e{GN[g]}{PN[p]}"
            for key in ("node", "nodemax", "interior", "off", "offint", "offintmax", "full", "fullint", "net"):
                L.append(macro(k + key.capitalize(), sig(row[key])))
            L.append(macro(k + "Pde", sig(row["pde"])))
            L.append(macro(k + "Change", f"{100 * (row['full'] / row['node'] - 1):+.1f}"))
            L.append(macro(k + "Unknowns", f"{row['unknowns']:,}".replace(",", "\\,")))
            L.append(macro(k + "Fit", f"{row['fit']:.0f}"))
    # FR4: finite volumes
    for p in PROBS:
        j = json.loads((rd / "sol" / f"fr4-{p}.json").read_text())
        k = f"e{GN['fr4']}{PN[p]}"
        L += [macro(k + "Res", sig(j["rel_residual"], 1)), macro(k + "Iters", str(j["iterations"])),
              macro(k + "H", f"{j['h']}"), macro(k + "Wall", f"{j['wall_s']:.0f}")]
        summary[f"fr4-{p}"] = j
    sir0 = json.loads((rd / "siren" / "slots-drift.json").read_text())
    L += [macro("eNparam", f"{sir0['nparam']:,}".replace(",", "\\,")), macro("eSpan", f"{sir0['span']:.0f}"),
          macro("eNfeatTwo", str(sir0["nfeat"])),
          macro("eNfeatThree", str(json.loads((rd / "siren" / "nofr4-drift.json").read_text())["nfeat"]))]
    (out / "errors.json").write_text(json.dumps(summary, indent=1, default=str))

    # convergence and validation
    conv = json.loads((rd / "conv.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, key, title in ((axs[0], "2d", "2D aligned (slots), drift"), (axs[1], "3d", "3D uniform, drift")):
        rows = conv[key]
        hs = np.array([r["h"] for r in rows])
        ax.loglog(hs, [r["node_rms"] for r in rows], "o-", color=SERIES[0], ms=4, label="copper nodes, RMS")
        ref = np.array(rows[-1]["probes"])
        dif = [np.sqrt(np.mean((np.array(r["probes"]) - ref) ** 2)) for r in rows[:-1]]
        ax.loglog(hs[:-1], dif, "s-", color=SERIES[1], ms=4, label="probes, RMS change vs finest")
        nominor(ax)
        ax.set_xlabel("fine-grid spacing $h$ [mm]")
        ax.set_ylabel("[V]")
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.legend(fontsize=7)
        L.append(macro(f"cv{'Two' if key == '2d' else 'Three'}Finest", sig(rows[-1]["node_rms"])))
        L.append(macro(f"cv{'Two' if key == '2d' else 'Three'}ProbeChange", sig(dif[-1])))
    fig.tight_layout()
    fig.savefig(out / "convergence.pdf")
    for r in conv["fd2d"]:
        L.append(macro(f"vdTwo{['Coarse', 'Mid', 'Fine'][conv['fd2d'].index(r)]}", sig(r["rms"])))
        L.append(macro(f"vdTwo{['Coarse', 'Mid', 'Fine'][conv['fd2d'].index(r)]}Max", sig(r["max"])))
    fc = rd / "fd2d_check.json"
    if fc.exists():
        hw = {0.05: "Coarse", 0.025: "Mid", 0.0125: "Fine"}
        for r in json.loads(fc.read_text())["rows"]:
            tag = f"fdTwo{hw[r['h']]}{'Shift' if r['shift'] else 'Placed'}"
            L += [macro(tag, sig(r["rms"])), macro(tag + "Cu", str(r["copper_nodes"]))]
    regions = conv["probe_regions"]
    tags = {"below W": "Below", "board 2 holes": "HolesTwo", "between boards": "Between",
            "board 1 holes": "HolesOne", "above shield": "Above"}
    for key, pre in (("fv3d", "vf"), ("fv3d_solid", "vs")):
        for r in conv[key]:
            hh = "Coarse" if r["h"] > 0.075 else "Fine"
            for reg in regions:
                L.append(macro(f"{pre}{hh}{tags[reg]}", sig(r[reg]["rms"])))

    # the bound-charge attempt at an analytic part for the FR4 boards
    fb = rd / "fr4basis.json"
    if fb.exists():
        f4 = json.loads(fb.read_text())
        L.append(macro("fbEqualBound", sig(f4["equal_eps"]["bound_over_copper"], 1)))
        for row in f4["holes"]:
            tag = "Eight" if row["n_wall"] == 8 else "TwentyFour"
            L += [macro(f"fb{tag}Copper", sig(row["copper_rms"], 2)), macro(f"fb{tag}Flux", sig(row["flux_rms"], 2))]
            vals = [row[k] for k in ("below W", "board 2 holes", "between boards", "board 1 holes", "above shield")]
            L += [macro(f"fb{tag}Lo", sig(min(vals), 2)), macro(f"fb{tag}Hi", sig(max(vals), 2))]

    # spurious charge of B_c between the nodes in the gaps (gap_charge.py)
    gc = rd / "gapcharge.json"
    if gc.exists():
        g = json.loads(gc.read_text())
        BIN = ["Edge", "Near", "Mid", "Far"]
        for model, tag in (("slots", "Two"), ("nofr4", "Three")):
            lay = g[model]["layers"]
            for k, b in enumerate(BIN):
                fr = [l["bins"][k]["frac"] for l in lay.values()]
                vp = [l["bins"][k]["v_plane"] for l in lay.values()]
                vh = [l["bins"][k]["v_at_h"] for l in lay.values()]
                L += [macro(f"gc{tag}{b}", sig(100 * max(fr))), macro(f"gc{tag}{b}V", sig(max(vp))),
                      macro(f"gc{tag}{b}Vh", sig(max(vh)))]
            L.append(macro(f"gc{tag}Decay", sig(g[model]["h"] / math.pi * 1e3)))

    # networks on the solid-board basis for the FR4 model (fr4_siren.py)
    fsd = rd / "fr4siren"
    RT = {"below W": "BelowW", "board 2 holes": "HolesTwo", "board 2 FR4": "FrTwo", "between boards": "Between",
          "board 1 holes": "HolesOne", "board 1 FR4": "FrOne", "above shield": "Above"}
    VT = {"multi": "Multi", "multi-pde1": "MultiPdeOne", "single": "Single", "multi-long": "MultiLong"}
    if (fsd / "reference.json").exists():
        ref = json.loads((fsd / "reference.json").read_text())
        for reg, t in RT.items():
            L += [macro(f"fsRefCoarse{t}", sig(ref["coarse"][reg]["rms"])),
                  macro(f"fsRefSolid{t}", sig(ref["solid"][reg]["rms"]))]
    first = True
    for v, t in VT.items():
        f = fsd / f"{v}.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        if first:
            for reg, rt in RT.items():
                L.append(macro(f"fsBasis{rt}", sig(j["probes"][reg]["basis"])))
            L += [macro("fsBasisWallFlux", sig(j["walls_basis"]["flux_rms"])),
                  macro("fsBasisFaceFlux", sig(j["faces_basis"]["flux_rms"])),
                  macro("fsBasisCu", sig(j["copper"]["basis"])), macro("fsRim", f"{j['rim']:g}"),
                  macro("fsNfeat", str(j["nfeat"])), macro("fsScale", f"{j['scale']:g}")]
            first = False
        for reg, rt in RT.items():
            L.append(macro(f"fs{t}{rt}", sig(j["probes"][reg]["full"])))
        L += [macro(f"fs{t}WallFlux", sig(j["walls"]["flux_rms"])), macro(f"fs{t}FaceFlux", sig(j["faces"]["flux_rms"])),
              macro(f"fs{t}WallJump", sig(j["walls"]["jump_rms"])), macro(f"fs{t}FaceJump", sig(j["faces"]["jump_rms"])),
              macro(f"fs{t}CuA", sig(j["copper"]["above_or_below_A"])),
              macro(f"fs{t}CuB", sig(j["copper"]["board_side_B"])),
              macro(f"fs{t}Steps", f"{j['steps']:,}".replace(",", "\\,")),
              macro(f"fs{t}Min", f"{j['wall_s'] / 60:.0f}"),
              macro(f"fs{t}Nparam", f"{j['nparam']:,}".replace(",", "\\,"))]
        L += [macro(f"fs{t}Pde{r}", sig(j["pde_rms_scaled"][r])) for r in "ABC"]

    # training curves
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex="col")
    for col, p in enumerate(("drift", "w")):
        u = unit(p)
        for g, name in (("slots", f"slots-{p}"), ("slice", f"slice0-{p}"), ("nofr4", f"nofr4-{p}")):
            z = np.load(rd / "siren" / f"{name}.npz")
            s = z["hist_step"]
            axs[0, col].loglog(s, z["hist_total"], color=GEOMC[g], label={"slots": "2D aligned", "slice": "2D slice",
                                                                          "nofr4": "3D uniform"}[g])
            axs[0, col].loglog(s, z["hist_pde"], color=GEOMC[g], lw=0.8, ls=":")
            axs[1, col].loglog(s, z["hist_rms_wire"] * u, color=GEOMC[g], lw=1.0)
            bc = json.loads((rd / "siren" / f"{name}.json").read_text())["basis"]["node_rms"] * u
            axs[1, col].axhline(bc, color=GEOMC[g], ls="--", lw=0.8)
        axs[0, col].set_title("drift" if p == "drift" else "weighting, W sensing", color=INK, fontsize=9)
        axs[0, col].set_ylabel("loss (solid: total, dotted: PDE term)")
        axs[1, col].set_ylabel("RMS copper error, " + ("mV" if p == "drift" else "ppm"))
        axs[1, col].set_xlabel("Adam step")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "loss.pdf")

    # edge profile of the copper error (basis), 2D aligned and 3D uniform, drift
    import torch
    import solve as SV
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for g in ("slots", "nofr4"):
        st, meta = SV.load(rd / "sol" / f"{g}-drift.npz", a.device)
        res = st.residuals()
        ds, es = [], []
        for sh, Ly, r in zip(st.sheets, st.layers, res):
            m = sh.rows.cpu().numpy()
            ds.append(-Ly.sdf(st.x, st.z)[m]), es.append(np.abs(r.cpu().numpy()[m]))
        d, e = np.concatenate(ds), np.concatenate(es)
        bins = np.geomspace(max(d[d > 0].min(), st.h / 4), d.max(), 18)
        mid, rms = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            k = (d >= lo) & (d < hi)
            if k.sum() > 10:
                mid.append(np.sqrt(lo * hi)), rms.append(np.sqrt(np.mean(e[k] ** 2)))
        ax.loglog(mid, rms, "o-", color=GEOMC[g], ms=3, label=f"{'2D aligned' if g == 'slots' else '3D uniform'} ($h$ = {st.h:g} mm)")
        ax.axvline(2 * st.h, color=GEOMC[g], ls=":", lw=0.8)
        del st
        torch.cuda.empty_cache()
    ax.set_xlabel("distance of the copper node from the nearest edge [mm]")
    ax.set_ylabel("RMS potential error [V]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "edge.pdf")
    (out / "errors.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
