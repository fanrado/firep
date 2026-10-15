#!/usr/bin/env python3
"""Transparency and field responses of the PDVD anode for one set of
electrode voltages and drift field (Phase 1 of the CRP2 study).

    crp2_case.py MODEL UNITS.npz OUT.npz --vw VOLTS --efield V_PER_MM
                 [--grid 72,40] [--kmax 6] [--device cuda:0]
    crp2_case.py MODEL UNITS.npz OUT.json --scan 0,10,100,... --efield E
                 [--grid 48,28]

MODEL: nofr4 (fitted single layers) or fr4 (finite volumes); UNITS from
crp2_units.py.  The drift potential is the superposition of the unit
solutions with the shield, U and V at their nominal biases, W at ``--vw`` and
the cathode at the potential that gives ``--efield`` above the shield.

Electrons start at y = 100 mm on a regular grid over the drift cell and
follow -E (crp2 uses the tracer of firep.strips) until they land.  For each
view the induced charge on strip j0 + k, with j0 the strip the electron
starts over and |k| <= kmax, is e (phi_0(r(t) - T_{j0+k}) - phi_0(r(0) -
T_{j0+k})): phi_0 the weighting potential of the sensing strip and T_j the
translation of the anode that takes strip 0 to strip j.  Currents on a
0.1 us grid are averaged over the electrons in each of ten impact bins
across the pitch (all electrons, wherever they end).

With ``--scan`` only the landing fractions are computed, for each V_W.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdvd as P  # noqa: E402
import fv  # noqa: E402
import solve as SV  # noqa: E402
from firep import strips as S  # noqa: E402

Y0 = 100.0
TICK = 0.1
NBIN = 10
UNITS = [p.name for p in P.PLANES] + ["cathode"]
YS_DRIFT = np.unique(np.r_[np.linspace(-10, -1, 37), np.arange(-1, 18.0, 0.01), np.linspace(18, 40, 89),
                           np.linspace(40, 120, 81)])
YS_WEIGHT = np.unique(np.r_[np.linspace(-10, -1, 19), np.arange(-1, 18.0, 0.025), np.linspace(18, 40, 45),
                            np.linspace(40, 102, 32)])


def cathode_potential(efield):
    """The cathode potential for a drift field ``efield`` [V/mm] above the
    shield (the definition of the nominal field)."""
    return P.plane("shield").potential - efield * (P.Y_HI - P.plane("shield").y)


class Drift:
    """The superposed drift field of one model, for the tracer."""

    def __init__(self, model, units_path, device):
        self.model, self.dev = model, torch.device(device)
        z = np.load(units_path)
        self.meta = json.loads(str(z["meta"]))
        if model == "nofr4":
            self.st = P.build("nofr4", "drift", self.meta["h"], self.meta["H"], device=device)
            self.u = {n: [torch.as_tensor(z[f"{n}_u{i}"], device=self.dev) for i in range(len(self.st.sheets))]
                      for n in UNITS}
            self.land_tol = 0.005
        else:
            self.V = {n: torch.as_tensor(z[n], device=self.dev) for n in UNITS}
            self.y = z["y"]
            self.land_tol = 0.5 * self.meta["h"]

    def volume(self, volts, v_cath):
        c = dict(volts, cathode=v_cath)
        if self.model == "nofr4":
            st = self.st
            st.u = [sum(c[n] * self.u[n][i] for n in UNITS) for i in range(len(st.sheets))]
            st.v_lo, st.v_hi = 0.0, v_cath
            st._spec = None
            return S.Volume(st, YS_DRIFT)
        V = sum(c[n] * self.V[n].double() for n in UNITS)
        m = self.meta
        sol = fv.FVSolution("drift", "fr4", m["theta"], m["Lx"], m["Lz"], m["hx"], m["hz"], self.y, V, 0, 0.0)
        return fv.FVVolume(sol)


class PotTable:
    """A spectral weighting potential tabulated plane by plane (potential
    only), with the interpolation of firep.strips.Volume."""

    def __init__(self, st, ys):
        self.cell, self.dev = st.cell, st.dev
        self.ys = torch.as_tensor(ys, device=st.dev, dtype=st.dt)
        self.V = torch.stack([st.plane(float(y)).float() for y in ys])
        self.Binv = torch.as_tensor(st.cell.Binv, device=st.dev, dtype=st.dt)

    _locate = S.Volume._locate
    _interp = S.Volume._interp

    def potential(self, xyz):
        return self._interp(self.V, xyz)


def weighting(model, view, device):
    path = Path(__file__).resolve().parent.parent / "runs" / "sol" / f"{model}-{view}.npz"
    if model == "nofr4":
        st, _ = SV.load(path, device)
        tab = PotTable(st, YS_WEIGHT)
        del st
        torch.cuda.empty_cache()
        return tab
    z = np.load(path)
    m = json.loads(str(z["meta"]))
    sol = fv.FVSolution(m["problem"], "fr4", m["theta"], m["Lx"], m["Lz"], m["hx"], m["hz"], z["y"],
                        torch.as_tensor(z["V"], device=device, dtype=torch.float32), m["iterations"],
                        m["rel_residual"])
    return fv.FVVolume(sol, dtype=torch.float32)


def strip_translation(p):
    """``(T1, Tpar)``: the translation of the anode that takes a strip of
    plane ``p`` to its neighbour, in physical (x, z), checked against the
    hole lattice; for U and V a shift along the strip is needed."""
    a = math.radians(p.angle)
    across = np.array([math.cos(a), -math.sin(a)])
    along = np.array([math.sin(a), math.cos(a)])
    rng = np.random.default_rng(0)
    x, z = rng.uniform(0, 30, 2000), rng.uniform(0, 30, 2000)
    for s in (0.0, 0.5 * P.A, P.A, 1.5 * P.A):
        T = p.pitch * across + s * along
        if np.allclose(P.hole_distance(x, z), P.hole_distance(x + T[0], z + T[1]), atol=1e-9):
            return T, across
    raise RuntimeError(f"no lattice translation for plane {p.name}")


def starts(n1, n2):
    e1, e2 = P.cell_vectors("nofr4", "drift")
    s, t = np.meshgrid((np.arange(n1) + 0.5) / n1, (np.arange(n2) + 0.5) / n2, indexing="ij")
    s, t = s.ravel(), t.ravel()
    return np.column_stack((s * e1[0] + t * e2[0], np.full(len(s), Y0), s * e1[1] + t * e2[1]))


def trace(vol, start, model, tol, store):
    """Follow electrons.  In a finite-volume field the boards' openings are
    the grid's staircase (fv.staircase_open), where the field has them."""
    layers = [S.Layer(p.name, p.y, P.layer_sdf(p, model), None) for p in P.PLANES]
    sol = getattr(vol, "sol", None)
    if sol is not None:
        nx, nz = sol.V.shape[1], sol.V.shape[2]
        op = fv.staircase_open("fr4", 0.0, sol.hx, sol.hz, nx, nz, sol.theta)
    else:
        op = P.open_sdf(model)
    r = S.trace(vol, start, boards=P.BOARDS, open_sdf=op, layers=layers, y_lo=P.Y_LO,
                y_hi=P.Y_HI, land_tol=tol, store_every=1 if store else 0)
    if sol is not None:
        r.label = fv.relabel_rims(r.label, r.end, sol.hx)
    return r


def fractions(labels):
    names, counts = np.unique(labels, return_counts=True)
    return {str(k): float(100 * c / len(labels)) for k, c in zip(names, counts)}


def responses(model, paths, start, label, end, kmax, device):
    """Per view: induced current [e/us] averaged per impact bin,
    ``(2 kmax + 1, NBIN, nt)``, the impact of each electron, and the bin
    edges.  An electron that lands on copper ends with exactly 1 on the strip
    it lands on and 0 on every other one (the tabulated weighting potential
    is not resolved within the last few micrometres)."""
    tmax = max(p[-1, 3] for p in paths)
    grid = np.arange(0.0, tmax + 2 * TICK, TICK)
    lens = [len(p) for p in paths]
    allp = np.vstack([p[:, :3] for p in paths])
    out = {}
    for p in P.PLANES[1:]:
        t0 = time.time()
        T1, across = strip_translation(p)
        xi = start[:, 0] * across[0] + start[:, 2] * across[1]
        j0 = np.round((xi - p.offset) / p.pitch).astype(int)
        imp = xi - p.offset - j0 * p.pitch                 # in [-pitch/2, pitch/2)
        b = np.clip(((imp / p.pitch + 0.5) * NBIN).astype(int), 0, NBIN - 1)
        xie = end[:, 0] * across[0] + end[:, 2] * across[1]
        jend = np.where(label == p.name, np.round((xie - p.offset) / p.pitch).astype(int), np.iinfo(int).min)
        on_cu = np.isin(label, [q.name for q in P.PLANES])
        jrep = np.repeat(j0, lens)
        tab = weighting(model, p.name, device)
        cur = np.zeros((2 * kmax + 1, NBIN, len(grid) - 1))
        cnt = np.bincount(b, minlength=NBIN).astype(float)
        for kk, k in enumerate(range(-kmax, kmax + 1)):
            sh = (jrep + k)[:, None] * T1[None, :]
            pts = np.column_stack((allp[:, 0] - sh[:, 0], allp[:, 1], allp[:, 2] - sh[:, 1]))
            phi = np.concatenate([tab.potential(torch.as_tensor(pts[i:i + 2 ** 20], device=tab.dev,
                                                                dtype=torch.float64)).double().cpu().numpy()
                                  for i in range(0, len(pts), 2 ** 20)])
            i0 = 0
            for e, (pth, n) in enumerate(zip(paths, lens)):
                ph = phi[i0:i0 + n].copy()
                i0 += n
                if on_cu[e]:
                    ph[-1] = 1.0 if jend[e] == j0[e] + k else 0.0
                q = np.interp(grid, pth[:, 3], ph - ph[0])
                cur[kk, b[e]] += np.diff(q) / TICK
        cur /= np.maximum(cnt, 1)[None, :, None]
        out[p.name] = dict(current=cur.astype(np.float32), impact=imp, count=cnt,
                           edges=p.pitch * (np.arange(NBIN + 1) / NBIN - 0.5))
        print(json.dumps({"view": p.name, "s": round(time.time() - t0, 1)}), flush=True)
        del tab
        torch.cuda.empty_cache()
    return grid[:-1] + 0.5 * TICK, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["nofr4", "fr4"])
    ap.add_argument("units")
    ap.add_argument("out")
    ap.add_argument("--vw", type=float, default=P.plane("w").potential)
    ap.add_argument("--efield", type=float, default=P.E_DRIFT, help="drift field above the shield [V/mm]")
    ap.add_argument("--scan", default=None, help="comma-separated V_W values: landing only")
    ap.add_argument("--grid", default=None, help="start grid n1,n2 over the drift cell")
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--field", default=None, help="a saved drift potential (chargeup.py) to use instead of "
                    "the superposed units (UNITS is then ignored)")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    drift = Drift(a.model, a.units, a.device) if not a.field else None
    nominal = {p.name: p.potential for p in P.PLANES}
    vc = cathode_potential(a.efield)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.scan:
        n1, n2 = (int(v) for v in (a.grid or "48,28").split(","))
        st0 = starts(n1, n2)
        res = dict(model=a.model, efield=a.efield, v_cathode=vc, n=len(st0), scan=[])
        for vw in (float(v) for v in a.scan.split(",")):
            t0 = time.time()
            vol = drift.volume(dict(nominal, w=vw), vc)
            r = trace(vol, st0, a.model, drift.land_tol, False)
            del vol
            torch.cuda.empty_cache()
            w = r.label == "w"
            row = dict(vw=vw, landing=fractions(r.label),
                       time_w_q=np.quantile(r.time[w], [0.05, 0.5, 0.95]).tolist() if w.any() else [])
            res["scan"].append(row)
            print(json.dumps({**row, "s": round(time.time() - t0, 1)}), flush=True)
        out.write_text(json.dumps(res, indent=1))
        return
    n1, n2 = (int(v) for v in (a.grid or "72,40").split(","))
    st0 = starts(n1, n2)
    t0 = time.time()
    if a.field:
        z = np.load(a.field, allow_pickle=True)
        m = json.loads(str(z["meta"]))
        sol = fv.FVSolution("drift", "fr4", m["theta"], m["Lx"], m["Lz"], m["hx"], m["hz"], z["y"],
                            torch.as_tensor(z["V"], device=a.device, dtype=torch.float64), 0, 0.0)
        vol, tol = fv.FVVolume(sol), 0.5 * m["h"]
        fs = json.loads(str(z["summary"]))
        assert abs(fs["vw"] - a.vw) < 1e-9 and abs(fs["efield"] - a.efield) < 1e-9, "field and case disagree"
    else:
        vol, tol = drift.volume(dict(nominal, w=a.vw), vc), drift.land_tol
    r = trace(vol, st0, a.model, tol, True)
    del vol, drift
    torch.cuda.empty_cache()
    summary = dict(model=a.model, field=a.field, vw=a.vw, efield=a.efield, v_cathode=vc, n=len(st0), grid=[n1, n2],
                   kmax=a.kmax, landing=fractions(r.label), trace_s=time.time() - t0)
    w = r.label == "w"
    summary["time_w_q"] = np.quantile(r.time[w], [0.05, 0.5, 0.95]).tolist() if w.any() else []
    print(json.dumps(summary), flush=True)
    t, resp = responses(a.model, r.paths, st0, r.label, r.end, a.kmax, a.device)
    arrays = dict(start=st0, label=r.label, time=r.time, end=r.end, t=t)
    for v, d in resp.items():
        for k, x in d.items():
            arrays[f"{v}_{k}"] = x
    sel = np.linspace(0, len(st0) - 1, 60).astype(int)
    arrays["paths"] = np.array([r.paths[i][::2] for i in sel], dtype=object)
    arrays["path_index"] = sel
    np.savez(out, summary=json.dumps(summary), **arrays)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
