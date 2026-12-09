"""One Morse case end to end, and scans over cases.

A case names: the truth table the simulation uses and its path scheme, the
table and scheme the SP's response is made from, the time scheme, the depo
pattern, and the electronics and filters.  :func:`run_case` returns, per
plane, the Morse numbers for every (along position, sampling phase) and their
mean, plus the intermediate arrays of the first one for the figures.
"""

from __future__ import annotations

import itertools
import json
import math
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from . import elec as E
from . import fit as Fi
from . import forward as F
from . import sp as S
from . import tables as T

REPO = Path(__file__).resolve().parents[3]


@dataclass
class Pattern:
    impacts: list[float] = field(default_factory=lambda: list(F.MORSE_IMPACTS))
    weights: list[float] | None = None  # Morse: equal
    length: float = 1.0  # mm along the electrode
    npts: int = 50
    along: list[float] = field(default_factory=lambda: [0.0])  # mm, track centres
    along_frac: list[float] | None = None  # or fractions of the table's crossing period
    phases: list[float] = field(default_factory=lambda: [0.0])  # us, within a tick
    t0: float = 20.0  # us
    charge: float = 2.5e5  # electrons per track

    @classmethod
    def named(cls, name: str, **kw) -> "Pattern":
        """``morse`` (six impacts 0..0.5, equal weights) or ``uniform``
        (impacts every pitch/20 over the half pitch, trapezoid weights: what
        charge spread evenly across the pitch has)."""
        if name == "morse":
            return cls(**kw)
        if name == "uniform":
            imp = list(np.round(np.arange(11) * 0.05, 4))
            w = [0.5] + [1.0] * 9 + [0.5]
            return cls(impacts=imp, weights=w, **kw)
        raise ValueError(f"pattern {name!r}")


@dataclass
class Case:
    detector: str = "pdhd"
    variant: str = "aligned-2D"
    planes: list[str] = field(default_factory=lambda: ["u", "v", "w"])
    truth: str | None = None  # table spec; default runs/results/<det>/<variant>.npz
    sim_scheme: str | dict = "wct"
    sp_table: str | None = None  # default: the truth table
    sp_scheme: str | dict = "wct"
    time_mode: str = "wct"  # wct | fine
    pattern: str | dict = "morse"
    wires: int = 14  # frame half width in electrodes
    quantize: bool = False
    time_flag: bool = False  # Gaus_wide zeroes DC
    filters: dict | None = None  # {"time": sigma MHz, "wire_ind": s, "wire_col": s}
    name: str = ""

    def table_spec(self, which: str = "truth") -> str:
        v = self.truth if which == "truth" else (self.sp_table or self.truth)
        return v or str(T.results_table_path(REPO, self.detector, self.variant))

    def label(self) -> str:
        if self.name:
            return self.name
        ss = T.PathScheme.parse(self.sim_scheme).name
        ps = T.PathScheme.parse(self.sp_scheme).name
        pat = self.pattern if isinstance(self.pattern, str) else self.pattern.get("name", "custom")
        sp = "" if not self.sp_table else f"+sp:{Path(self.sp_table).name.split('.')[0]}"
        return f"{self.detector}/{self.variant} sim[{ss}] sp[{ps}]{sp} {self.time_mode} {pat}"

    def to_dict(self):
        return asdict(self)

    def pattern_obj(self) -> Pattern:
        if isinstance(self.pattern, dict):
            d = dict(self.pattern)
            name = d.pop("name", None)
            return Pattern.named(name, **d) if name else Pattern(**d)
        return Pattern.named(self.pattern)

    def electronics(self):
        el, fl = E.preset(self.detector)
        el.quantize = self.quantize
        fl.time.flag = self.time_flag
        if self.filters:
            f = self.filters
            if "time" in f:
                fl.time.sigma = float(f["time"])
            if "wire_ind" in f:
                fl.wire_ind.sigma = float(f["wire_ind"]) / math.sqrt(math.pi)
            if "wire_col" in f:
                fl.wire_col.sigma = float(f["wire_col"]) / math.sqrt(math.pi)
        return el, fl


@dataclass
class PlaneResult:
    plane: str
    smear_long: float  # mean over along x phase
    smear_tran: float
    smear_long_std: float
    smear_tran_std: float
    binned_long: float
    binned_tran: float
    runs: list[dict]  # per (along, phase): MorseSummary dicts + keys
    keep: dict = field(default_factory=dict, repr=False)  # arrays for plots

    def to_dict(self):
        d = asdict(self)
        d.pop("keep")
        return d


def _nanmean(v):
    v = np.asarray([x for x in v if x is not None], float)
    v = v[np.isfinite(v)]
    return (float(v.mean()), float(v.std())) if len(v) else (float("nan"), float("nan"))


def run_plane(case: Case, plane: str, keep: bool = True) -> PlaneResult:
    truth = T.load_table(case.table_spec("truth"), plane)
    sp_tab = truth if not case.sp_table else T.load_table(case.table_spec("sp"), plane)
    el, fl = case.electronics()
    sim = T.PathScheme.parse(case.sim_scheme).sample(truth)
    sps = T.PathScheme.parse(case.sp_scheme).sample(sp_tab)
    proc = S.from_sampled(sps, el, fl)
    pat = case.pattern_obj()
    runs = []
    kept = {}
    along = pat.along
    if pat.along_frac is not None and truth.along_length:
        along = [f * truth.along_length for f in pat.along_frac]
    for ia, (z0, ph) in enumerate(itertools.product(along, pat.phases)):
        frames, signals = [], []
        for u in pat.impacts:
            dep = F.morse_line(truth.pitch, u, pat.length, pat.npts, z0, pat.t0 + ph, pat.charge)
            fr = F.simulate(dep, sim, el, case.time_mode, wires=(-case.wires, case.wires))
            s = proc.deconvolve(fr) / pat.charge
            frames.append(fr)
            signals.append(s)
        ms = Fi.morse_summary(signals, pat.weights)
        runs.append(dict(along=z0, phase=ph, **ms.to_dict()))
        if keep and ia == 0:
            kept = dict(frames=frames, signals=signals, summary=ms, truth=truth, sp_table=sp_tab,
                        sim=sim, sps=sps, proc=proc, pattern=pat, elec=el, filters=fl)
    sl, sls = _nanmean([r["smear_long"] for r in runs])
    st, sts = _nanmean([r["smear_tran"] for r in runs])
    bl, _ = _nanmean([r["extra"]["binned_long_total"] for r in runs])
    bt, _ = _nanmean([r["extra"]["binned_tran_mean"] for r in runs])
    return PlaneResult(plane=plane, smear_long=sl, smear_tran=st, smear_long_std=sls,
                       smear_tran_std=sts, binned_long=bl, binned_tran=bt, runs=runs, keep=kept)


@dataclass
class CaseResult:
    case: Case
    planes: list[PlaneResult]

    def depofluxsplat(self) -> dict:
        """DepoFluxSplat's configuration values (ticks, pitches), U V W order."""
        return dict(smear_long=[p.smear_long for p in self.planes],
                    smear_tran=[p.smear_tran for p in self.planes])

    def to_dict(self):
        return dict(case=self.case.to_dict(), label=self.case.label(),
                    depofluxsplat=self.depofluxsplat(),
                    planes=[p.to_dict() for p in self.planes])

    def table(self) -> str:
        lines = [self.case.label(), "|plane|smear_long [tick]|smear_tran [pitch]|binned long|binned tran|",
                 "|-----|----|-----|----|----|"]
        for p in self.planes:
            lines.append(f"|{p.plane}|{p.smear_long:.3f} ± {p.smear_long_std:.3f}|"
                         f"{p.smear_tran:.3f} ± {p.smear_tran_std:.3f}|{p.binned_long:.3f}|{p.binned_tran:.3f}|")
        return "\n".join(lines)


def run_case(case: Case, keep: bool = True) -> CaseResult:
    return CaseResult(case=case, planes=[run_plane(case, p, keep) for p in case.planes])


# --------------------------------------------------------------------------
# scans
# --------------------------------------------------------------------------


def expand(scan: dict) -> list[Case]:
    """``{"base": {...}, "grid": {key: [values], ...}}`` -> cases (product)."""
    base = scan.get("base", {})
    grid = scan.get("grid", {})
    keys = list(grid)
    out = []
    for vals in itertools.product(*(grid[k] for k in keys)) if keys else [()]:
        d = deepcopy(base)
        d.update(dict(zip(keys, vals)))
        out.append(Case(**d))
    return out


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=_json))


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(type(o))
