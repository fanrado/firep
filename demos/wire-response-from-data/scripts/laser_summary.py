#!/usr/bin/env python3
"""Summarise PDHD laser CSV files: timing, stages, geometry, suitability.

    laser_summary.py WIRES OUTDIR CSV [CSV ...] [--anode 0] [--control 2]
                     [--parallel 10] [--near-port 50]

For each file (shots as recorded, no mirroring):

- timing: first/last shot in UTC (TIMESTAMP is the DAQ's 62.5 MHz clock since
  the Unix epoch, so these times locate the raw-data records), shots, rate;
- stages: which of RNN800 / RNN600 / LSTAGE move, the number of distinct
  beam settings and shots per setting (repeats allow averaging);
- port position (LArSoft cm) and beam direction ranges (azimuth in the
  horizontal x-z plane from +z, and dip below horizontal);
- target and control anodes: fraction of shots whose beam enters the anode's
  active volume, median track length there, the drift-distance range covered
  (distance from the anode plane), and how far from the port the beam enters
  (the region near the periscope is where real beams are not clean tracks);
- on the target: per plane the angle from the drift direction in the (drift,
  pitch) plane, and the fraction of shots within --parallel degrees of the
  plane's wire direction (tracks along the wires sample one impact position,
  which breaks the impact-bin degeneracy).

Writes OUTDIR/laser-summary.csv, laser-summary.md and laser-summary.pdf (one
page per file).
"""
import argparse
import csv
import datetime as dt
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import laser
import wires
from laser_coverage import clip_all, plane_angles

PLANES = "UVW"
CLOCK = 62.5e6


def utc(ts):
    return dt.datetime.fromtimestamp(ts / CLOCK, dt.timezone.utc)


def settings(c):
    """Distinct beam settings (direction to 1e-4, port to 0.1 mm)."""
    key = np.column_stack([np.round(c["direction"], 4), np.round(c["origin"], 1)])
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return inv.ravel(), counts


def anode_stats(o, d, box, anode_x):
    seg, length = clip_all(o, d, *box)
    hit = length > 0
    out = dict(frac=float(hit.mean()), seg=seg, hit=hit)
    if hit.any():
        out["len_med"] = float(np.median(length[hit])) / 10
        xs = seg[hit][:, :, 0]
        dist = np.abs(xs - anode_x) / 10
        out["drift_min"] = float(dist.min())
        out["drift_max"] = float(dist.max())
        entry = np.linalg.norm(seg[hit][:, 0] - o[hit], axis=1) / 10
        out["entry_med"] = float(np.median(entry))
        out["entry_min"] = float(entry.min())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wires")
    ap.add_argument("outdir")
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--anode", type=int, default=0)
    ap.add_argument("--control", type=int, default=2)
    ap.add_argument("--parallel", type=float, default=10.0, help="deg")
    ap.add_argument("--near-port", type=float, default=50.0,
                    help="cm; beam entry closer than this to the port is flagged")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    store = wires.load(a.wires)
    box_t, box_c = wires.active_box(store, a.anode), wires.active_box(store, a.control)
    planes = wires.active_face(store, a.anode)
    ax_t = min((p["x"] for p in planes), key=abs)          # plane nearest the cathode
    ax_c = min((p["x"] for p in wires.active_face(store, a.control)), key=abs)

    rows, empty = [], []
    pdf = PdfPages(out / "laser-summary.pdf")
    for path in a.csv:
        if sum(1 for _ in open(path)) < 2:
            empty.append(Path(path).name)
            continue
        c = laser.read_csv(path)
        o, d, ts = c["origin"], c["direction"], c["timestamp"]
        inv, counts = settings(c)
        moving = [k for k in ("rnn800", "rnn600", "lstage") if np.ptp(c[k]) > 0]
        az = np.degrees(np.arctan2(d[:, 0], d[:, 2]))
        # report azimuth around its circular mean, so scans across +-180 read right
        az0 = np.degrees(np.arctan2(np.sin(np.radians(az)).mean(), np.cos(np.radians(az)).mean()))
        daz = (az - az0 + 180.0) % 360.0 - 180.0
        dip = np.degrees(np.arcsin(-d[:, 1]))
        st, sc = anode_stats(o, d, box_t, ax_t), anode_stats(o, d, box_c, ax_c)
        row = dict(
            file=Path(path).name.replace("angles_pos_cib_data_", "").replace(".iols.out.csv", ""),
            start_utc=utc(ts[0]).strftime("%Y-%m-%d %H:%M:%S"),
            end_utc=utc(ts[-1]).strftime("%H:%M:%S"),
            ts_first=int(ts[0]), ts_last=int(ts[-1]),
            shots=len(ts), rate_hz=round(CLOCK / np.median(np.diff(ts)), 2) if len(ts) > 1 else 0,
            moving="+".join(moving) or "none",
            settings=len(counts), per_setting=round(float(np.median(counts)), 1),
            port_x=round(o[:, 0].mean() / 10, 1), port_y=round(o[:, 1].mean() / 10, 1),
            port_z=round(o[:, 2].mean() / 10, 1),
            port_spread_cm=round(float(np.linalg.norm(o.std(0))) / 10, 2),
            az_mid=round(az0, 1), az_half=round(float(np.abs(daz).max()), 1),
            dip_min=round(dip.min(), 1), dip_max=round(dip.max(), 1),
            t_frac=round(st["frac"], 3), t_len=round(st.get("len_med", 0), 0),
            t_drift=f"{st['drift_min']:.0f}-{st['drift_max']:.0f}" if "drift_min" in st else "",
            t_entry=round(st.get("entry_med", 0), 0),
            t_near=int(np.sum(st["hit"])) and round(float(np.mean(
                np.linalg.norm(st["seg"][st["hit"]][:, 0] - o[st["hit"]], axis=1) / 10
                < a.near_port)), 2),
            c_frac=round(sc["frac"], 3), c_len=round(sc.get("len_med", 0), 0),
        )
        ang = plane_angles(d[st["hit"]], planes) if st["hit"].any() else None
        for ip, P in enumerate(PLANES):
            if ang is None:
                row[f"{P}_thp"] = ""
                row[f"{P}_par"] = 0.0
                continue
            thp, thw = ang[ip]
            row[f"{P}_thp"] = f"{thp.min():.0f}-{thp.max():.0f}"
            row[f"{P}_par"] = round(float(np.mean(thw < a.parallel)), 3)
        rows.append(row)

        # one page per file
        fig, axs = plt.subplots(2, 2, figsize=(11, 8))
        for lo, hi, lab in [(*box_t, f"anode {a.anode}"), (*box_c, f"anode {a.control}")]:
            for k, (i, j) in enumerate([(2, 1), (2, 0)]):
                axs[0, k].add_patch(plt.Rectangle((lo[i], lo[j]), hi[i] - lo[i], hi[j] - lo[j],
                                                  fill=False, color="0.4"))
                axs[0, k].text(lo[i] + 50, hi[j] - 250, lab, color="0.4", fontsize=8)
        big = max(1, len(o) // 300)
        for s_, col in [(st, "C3"), (sc, "C0")]:
            for sgm in s_["seg"][::big]:
                if np.isnan(sgm).any():
                    continue
                axs[0, 0].plot(sgm[:, 2], sgm[:, 1], color=col, lw=0.4, alpha=0.5)
                axs[0, 1].plot(sgm[:, 2], sgm[:, 0], color=col, lw=0.4, alpha=0.5)
        axs[0, 0].plot(o[:, 2], o[:, 1], "k*", ms=8)
        axs[0, 1].plot(o[:, 2], o[:, 0], "k*", ms=8)
        axs[0, 0].set(xlabel="z [mm]", ylabel="y [mm]", title="wire-plane view")
        axs[0, 1].set(xlabel="z [mm]", ylabel="x [mm]", title="top view")
        tmin = (ts - ts[0]) / CLOCK
        axs[1, 0].plot(tmin, az0 + daz, ".", ms=2, label="azimuth")
        axs[1, 0].plot(tmin, dip, ".", ms=2, label="dip")
        axs[1, 0].set(xlabel="seconds since first shot", ylabel="deg", title="beam direction")
        axs[1, 0].legend(frameon=False, fontsize=8)
        if ang is not None:
            for ip, P in enumerate(PLANES):
                axs[1, 1].hist(ang[ip][1], bins=90, range=(0, 90), histtype="step", label=P)
            axs[1, 1].axvline(a.parallel, color="k", lw=0.5, ls=":")
            axs[1, 1].legend(frameon=False, fontsize=8)
        axs[1, 1].set(xlabel="angle to wires in wire plane [deg] (shots in target)",
                      title=f"target: {100 * st['frac']:.0f}% of shots")
        fig.suptitle(f"{row['file']}  ({row['start_utc']} UTC, {row['shots']} shots, "
                     f"moving: {row['moving']})", fontsize=10)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    pdf.close()

    keys = list(rows[0].keys())
    with open(out / "laser-summary.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    show = ["file", "start_utc", "shots", "moving", "settings", "per_setting",
            "port_z", "az_mid", "az_half", "dip_min", "dip_max",
            "t_frac", "t_len", "t_drift", "t_entry", "t_near", "c_frac",
            "U_thp", "V_thp", "W_thp", "U_par", "V_par", "W_par"]
    with open(out / "laser-summary.md", "w") as fp:
        fp.write("| " + " | ".join(show) + " |\n")
        fp.write("|" + "---|" * len(show) + "\n")
        for r in rows:
            fp.write("| " + " | ".join(str(r[k]) for k in show) + " |\n")
        if empty:
            fp.write("\nEmpty files (header only): " + ", ".join(empty) + "\n")


if __name__ == "__main__":
    main()
