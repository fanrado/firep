#!/usr/bin/env python3
"""Inspect PDHD raw DAQ files against laser CSVs; extract records as frames.

    daq_inspect.py list DAQ.hdf5 [CSV ...]              # records, triggers, CSV match
    daq_inspect.py frame DAQ.hdf5 RECORD OUT.npz [--png OUT.png] [--chanmap MAP]
    daq_inspect.py extract DAQ.hdf5 OUT.npz [--anodes 0,2] [--ticks LO,HI]

``list``: every trigger record's number, trigger timestamp (DAQ 62.5 MHz clock
since the epoch, shown in UTC), trigger type and run, and, given laser CSVs,
the matching shot (file and row) by exact timestamp.

``frame``: one record decoded with xerosere's ``daq_hdf_to_arrow`` (WIBEth
decoding and the PD2HD offline channel map) into a WCT frame file
(``frame_raw_<record>``, ``channels_raw_<record>``, ``tickinfo_raw_<record>``,
raw ADC), with per-plane baselines and saturation (samples at 0 or 16383)
reported for each anode, and optionally an image of every plane.

``extract``: every record of the file, decoded as for ``frame``, cropped to
the given anodes and tick window, into one file: ``frame_a<anode>_<trigger>``
(raw ADC, int16, channels x ticks) plus arrays ``triggers``, ``timestamps``,
``anodes`` and ``ticks`` (the window).  Records are processed one at a time.

Uses the HDF5 command-line tools (h5ls, h5dump, h5copy) and env.sh's xerosere
installation; no Python HDF5 module is needed.
"""
import argparse
import datetime as dt
import os
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

CLOCK = 62.5e6
ADC_MAX = 16383
PLANES = [("U", 0, 800), ("V", 800, 1600), ("W", 1600, 2560)]
XEROSERE = Path(os.environ.get("XEROSERE_TOP", Path.home() / "dune/xerosere"))
DEFAULT_MAP = XEROSERE / "devel/dune-daq-codec/data/channelmaps/pd2hd/PD2HDChannelMap_v6.txt"


def run(*cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def records(path):
    return [line.split()[0] for line in run("h5ls", path).splitlines()
            if line.startswith("TriggerRecord")]


def dataset(path, name):
    """Read a 1D dataset's raw bytes via h5dump -b."""
    with tempfile.NamedTemporaryFile(suffix=".bin") as tmp:
        run("h5dump", "-d", name, "-b", "LE", "-o", tmp.name, path)
        return Path(tmp.name).read_bytes()


def header(path, rec):
    names = [l.split()[0] for l in run("h5ls", "-r", f"{path}/{rec}/RawData").splitlines()
             if "TriggerRecordHeader" in l]
    b = dataset(path, f"/{rec}/RawData/{names[0].lstrip('/')}")
    _, _, trn, ts, ncomp, runno, status, ttype, _, _ = struct.unpack_from("<IIQQQIIQHH", b, 0)
    return dict(record=rec, trigger=trn, ts=ts, type=ttype, run=runno, ncomp=ncomp)


def load_csvs(paths):
    shots = {}
    for p in paths:
        if sum(1 for _ in open(p)) < 2:          # header-only file
            continue
        ts = np.loadtxt(p, delimiter=";", skiprows=1, usecols=[0], dtype=np.int64, ndmin=1)
        for i, t in enumerate(ts):
            shots[int(t)] = (Path(p).name.replace("angles_pos_cib_data_", "")
                             .replace(".iols.out.csv", ""), i)
    return shots


def cmd_list(a):
    shots = load_csvs(a.csv) if a.csv else {}
    print("record  trigger  UTC                          type        run    laser shot")
    nmatch = 0
    recs = records(a.daq)
    for rec in recs:
        h = header(a.daq, rec)
        when = dt.datetime.fromtimestamp(h["ts"] / CLOCK, dt.timezone.utc)
        m = shots.get(h["ts"])
        nmatch += m is not None
        print(f"{rec:24s} {h['trigger']:6d}  {when}  {h['type']:#010x}  {h['run']}  "
              + (f"{m[0]} #{m[1]}" if m else "-"))
    if shots:
        print(f"{nmatch} of {len(recs)} records match a laser shot exactly")


def decode(daq, rec, chanmap):
    """Raw ADC frame (offline channel x tick, int16) of one record."""
    with tempfile.TemporaryDirectory() as tmp:
        one, arrow = f"{tmp}/one.hdf5", f"{tmp}/arrow.hdf5"
        run("h5copy", "-i", daq, "-o", one, "-s", f"/{rec}", "-d", f"/{rec}", "-p")
        run("daq_hdf_to_arrow", one, arrow, str(chanmap))
        g = f"/{rec}/traces"
        ch = np.frombuffer(dataset(arrow, f"{g}/wc.trace.channel"), "<i4")
        q = np.frombuffer(dataset(arrow, f"{g}/wc.trace.charge"), "<f4")
        off = np.frombuffer(dataset(arrow, f"{g}/wc.trace.charge.__offsets__"), "<i8")
    n = int(np.diff(off).max())
    frame = np.zeros((ch.max() + 1, n), np.int16)
    for i, c in enumerate(ch):
        frame[c, :off[i + 1] - off[i]] = q[off[i]:off[i + 1]]
    return frame


def cmd_extract(a):
    anodes = [int(x) for x in a.anodes.split(",")]
    lo, hi = (int(x) for x in a.ticks.split(","))
    out, trig, tss = {}, [], []
    for rec in records(a.daq):
        h = header(a.daq, rec)
        frame = decode(a.daq, rec, a.chanmap)
        for an in anodes:
            out[f"frame_a{an}_{h['trigger']}"] = frame[2560 * an:2560 * (an + 1), lo:hi]
        trig.append(h["trigger"])
        tss.append(h["ts"])
    np.savez_compressed(a.out, triggers=np.array(trig), timestamps=np.array(tss, np.int64),
                        anodes=np.array(anodes), ticks=np.array([lo, hi]), **out)
    print(f"{a.daq}: {len(trig)} records -> {a.out}")


def cmd_frame(a):
    rec = a.record if a.record.startswith("TriggerRecord") else f"TriggerRecord{int(a.record):05d}.0000"
    frame = decode(a.daq, rec, a.chanmap)
    n = frame.shape[1]
    num = int(rec[len("TriggerRecord"):].split(".")[0])
    h = header(a.daq, rec)
    np.savez_compressed(a.out, **{f"frame_raw_{num}": frame,
                                  f"channels_raw_{num}": np.arange(frame.shape[0], dtype=np.int32),
                                  f"tickinfo_raw_{num}": np.array([0.0, 512.0, 0.0])})
    print(f"{rec}: trigger {h['trigger']} at "
          f"{dt.datetime.fromtimestamp(h['ts'] / CLOCK, dt.timezone.utc)}, "
          f"{frame.shape[0]} channels x {n} ticks -> {a.out}")
    print("anode plane  baseline(median)  channels at 0 / 16383")
    for an in range(frame.shape[0] // 2560):
        for P, lo, hi in PLANES:
            x = frame[2560 * an + lo:2560 * an + hi]
            print(f"  {an}    {P}      {np.median(x):8.0f}         "
                  f"{int((x <= 0).any(1).sum()):4d} / {int((x >= ADC_MAX).any(1).sum()):4d}")
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        na = frame.shape[0] // 2560
        fig, ax = plt.subplots(na, 3, figsize=(15, 3.4 * na))
        for an in range(na):
            for ip, (P, lo, hi) in enumerate(PLANES):
                x = frame[2560 * an + lo:2560 * an + hi].astype(float)
                x -= np.median(x, axis=1, keepdims=True)
                v = np.percentile(np.abs(x), 99.5)
                ax[an, ip].imshow(x.T, aspect="auto", origin="lower", cmap="RdBu_r",
                                  vmin=-v, vmax=v, extent=[2560 * an + lo, 2560 * an + hi, 0, n])
                ax[an, ip].set_title(f"anode {an} {P}", fontsize=9)
        fig.suptitle(f"{Path(a.daq).name} {rec}", fontsize=10)
        fig.tight_layout()
        fig.savefig(a.png, dpi=60)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("list")
    l.add_argument("daq")
    l.add_argument("csv", nargs="*")
    f = sub.add_parser("frame")
    f.add_argument("daq")
    f.add_argument("record", help="record number or group name")
    f.add_argument("out")
    f.add_argument("--png")
    f.add_argument("--chanmap", default=str(DEFAULT_MAP))
    e = sub.add_parser("extract")
    e.add_argument("daq")
    e.add_argument("out")
    e.add_argument("--anodes", default="0,2")
    e.add_argument("--ticks", default="0,5888")
    e.add_argument("--chanmap", default=str(DEFAULT_MAP))
    a = ap.parse_args()
    {"list": cmd_list, "frame": cmd_frame, "extract": cmd_extract}[a.cmd](a)


if __name__ == "__main__":
    main()
