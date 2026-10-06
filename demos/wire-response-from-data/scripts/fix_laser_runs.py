#!/usr/bin/env python3
"""Repair the PDHD laser run list pasted from a web spreadsheet.

    fix_laser_runs.py IN.csv OUT.csv

The paste inserted a growing (then fixed) number of empty cells between the
sixth column (Goal) and the seven-column block that follows (subfiles,
triggers, Good?, CIB trigger status, Positions logged?, Standard readout?,
Trigger type), and left the notes after that block.  For each row: the first
six cells are kept; the block starts at the first non-empty cell after them
(a block whose leading cells were genuinely empty is detected from its
TRUE/FALSE and On/Off fields); every non-empty cell after the block is a note
and the notes are joined.  Rows are written with the header's 17 columns.
"""
import csv
import sys

HEAD = ["date", "run", "hv_set", "hv", "periscope", "goal", "subfiles", "triggers",
        "good", "cib_trigger", "positions_logged", "standard_readout", "trigger_type", "notes"]
BOOL = {"TRUE", "FALSE"}


def repair(row):
    fixed = row[:6]
    rest = row[6:]
    # anchor on the Good? field (TRUE/FALSE) followed by On/Off: block = [k-2, k+5)
    k = next((i for i in range(len(rest) - 1)
              if rest[i].strip().upper() in BOOL and rest[i + 1].strip() in ("On", "Off")), None)
    if k is None:
        nonempty = [c for c in rest if c.strip()]
        return fixed + [""] * 7 + [" | ".join(nonempty)]
    block = rest[max(0, k - 2):k + 5]
    block = [""] * (7 - len(block)) + block
    notes = [c.strip() for c in rest[k + 5:] if c.strip()]
    return fixed + block + [" | ".join(notes)]


def main(src, dst):
    with open(src, newline="") as fp:
        rows = list(csv.reader(fp))
    out = [repair(r) for r in rows[1:] if any(c.strip() for c in r)]
    with open(dst, "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(HEAD)
        w.writerows(out)
    for r in out:
        print(f"{r[0]:>10} run {r[1]:>6} HV {r[2]:>7}/{r[3]:>10} P{r[4]} trig {r[7]:>5} good {r[8]:5} "
              f"pos {r[10]:5} {r[12]:18} | {r[5]} | {r[13]}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
