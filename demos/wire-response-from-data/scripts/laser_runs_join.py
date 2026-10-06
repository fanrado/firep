#!/usr/bin/env python3
"""Join the laser CSV summary with the (repaired) laser run list.

    laser_runs_join.py SUMMARY.csv RUNS.csv OUT.csv [--nominal-kv 176]

Each laser CSV file (laser_summary.py) is matched to a run of the run list
(fix_laser_runs.py) by date and shot count: the run list's date (local) must
be the CSV's UTC date or the day after (filenames are CET, runs may start
near midnight), and its trigger count must equal the CSV's shots; among
several such runs the earliest not yet taken is used (CSV start times and
run numbers both increase with time).  Adds the
run number, HV (kV, set and read back), periscope, attenuation setting
(parsed from the notes when present), and the notes; flags HV away from the
nominal field.
"""
import argparse
import csv
import datetime as dt
import re


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("summary")
    ap.add_argument("runs")
    ap.add_argument("output")
    ap.add_argument("--nominal-kv", type=float, default=176.0)
    a = ap.parse_args()
    runs = list(csv.DictReader(open(a.runs)))
    for r in runs:
        try:
            r["_date"] = dt.datetime.strptime(r["date"], "%m/%d/%Y").date()
        except ValueError:
            r["_date"] = None
    rows = sorted(csv.DictReader(open(a.summary)), key=lambda s: s["start_utc"])
    out, used = [], set()
    for s in rows:
        d = dt.datetime.strptime(s["start_utc"][:10], "%Y-%m-%d").date()
        cands = [r for r in runs if r["_date"] in (d, d + dt.timedelta(days=1))
                 and r["triggers"].strip() == s["shots"].strip() and r["run"] not in used]
        # several runs with the same date and count: CSV start times and run
        # numbers both increase with time, so take the earliest unused run
        cands.sort(key=lambda r: int(r["run"]))
        r = cands[0] if cands else None
        if r:
            used.add(r["run"])
        note = r["notes"] if r else ""
        att = re.search(r"(-?\d+)\s*att(?:enuation|en)?", note + " " + (r["goal"] if r else ""))
        hv = float(r["hv_set"]) / 1000 if r and r["hv_set"] else float("nan")
        out.append(dict(file=s["file"], start_utc=s["start_utc"], shots=s["shots"],
                        run=r["run"] if r else "",
                        hv_kv=f"{hv:g}", hv_read_kv=f"{float(r['hv']) / 1000:.2f}" if r and r["hv"] else "",
                        hv_flag="" if not r or abs(hv - a.nominal_kv) < 1 else "NON-NOMINAL",
                        periscope=r["periscope"] if r else "", atten=att.group(1) if att else "",
                        t_frac=s["t_frac"], c_frac=s["c_frac"],
                        goal=r["goal"] if r else "", notes=note))
    with open(a.output, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for o in out:
        print(f"{o['file']:20s} {o['shots']:>5} run {o['run']:>9} HV {o['hv_kv']:>4} kV {o['hv_flag']:11s} "
              f"P{o['periscope']:1s} att {o['atten']:>6} target {float(o['t_frac']):.2f} | {o['goal']}")


if __name__ == "__main__":
    main()
