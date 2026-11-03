"""Output forms: WCT and tred tables, and the functional runtimes.

The runtimes are checked against firep itself (values, gradients, the drifted
path and the Ramo currents) and against each other: the emitted Python, C++
and JavaScript must agree to round-off.  C++ and JavaScript are skipped when
no compiler or ``node`` is found (``FIREP_NODE`` may name the binary).
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from firep import pixel as X
from firep import response as R
from firep.export import emit, spec as S, tred, wct
from firep.export.runtime import firep_function as ff

from test_response import _combined

DT = torch.float64


@pytest.fixture(scope="module")
def cm():
    c = _combined()
    torch.manual_seed(3)
    with torch.no_grad():
        c.model.output_scale.fill_(3.0)  # a live network term, so the SIREN is exercised
    return c


@pytest.fixture(scope="module")
def spec2d(cm):
    return S.combined_spec(cm)


def _points(cm, n=60, span=12.0):
    rng = np.random.default_rng(5)
    p = np.column_stack((rng.uniform(-span, span, n), rng.uniform(-9, 99, n)))
    return p[cm.geom.min_gap_distance(p) > 0.05]


# --------------------------------------------------------------------------
# the spec and the Python runtime against firep
# --------------------------------------------------------------------------


def test_spec_has_every_term_and_folds_the_weighting_unit(spec2d):
    assert [t["type"] for t in spec2d["potentials"]["drift"]["terms"]] == \
        ["linear_y", "wire_rows", "siren"]
    # the analytic weighting solves have a zero head: no network term
    assert [t["type"] for t in spec2d["potentials"]["weight-w"]["terms"]] == \
        ["linear_y", "wire_rows"]
    assert spec2d["potentials"]["weight-w"]["terms"][1].get("wall")  # q >= 1 wall terms present


def test_runtime_potential_and_gradient_match_firep(cm, spec2d):
    fr = ff.FieldResponse(spec2d)
    p = _points(cm)
    t = torch.tensor(p, requires_grad=True)
    v = cm.model(t)[:, 0]
    (g,) = torch.autograd.grad(v.sum(), t)
    assert np.allclose(fr.potential("drift").value(p), v.detach().numpy(), rtol=0, atol=1e-9)
    assert np.allclose(fr.potential("drift").grad(p), g.numpy(), rtol=0, atol=1e-9)
    for plane in "uvw":
        assert np.allclose(fr.weighting(plane, p), cm.weighting_potential(plane, p), atol=1e-12)
        assert np.allclose(-fr.potential(f"weight-{plane}").grad(p),
                           cm.weighting_field(plane, p), atol=1e-12)


def test_runtime_response_reproduces_firep(cm, spec2d):
    # One impact: firep's shared step is then this path's own, so the paths are
    # the same step for step and the currents agree to round-off.
    fr = ff.FieldResponse(spec2d)
    y0 = spec2d["response"]["defaults"]["y_start"]
    res = R.response(cm, x0=np.array([0.7]), y_start=y0, tick=0.1)
    path = fr.drift([0.7, y0])
    assert path.landed == res.landed[0] == "w"
    last = int(np.ceil(path.t[-1] / 0.1)) - 1          # the tick holding the landing
    q0 = {pl: fr.weightings(pl, path.p[:1], list(res.offsets))[:, 0] for pl in res.planes}
    for ip, plane in enumerate(res.planes):
        cur = fr.ramo(path, plane, offsets=list(res.offsets), nticks=res.current.shape[-1])
        # identical up to the landing; there the runtime ends on exactly 1 or 0
        assert np.allclose(cur[:, :last], res.current[ip, :, 0, :last], rtol=0, atol=1e-9)
        end = np.array([1.0 if (plane == "w" and o == path.index) else 0.0 for o in res.offsets])
        assert np.allclose(cur.sum(1) * 0.1, end - q0[plane], rtol=0, atol=1e-12)


def test_ramo_takes_any_path_and_conserves_charge(spec2d):
    # A user's stepper: the reference path resampled on an irregular grid.
    fr = ff.FieldResponse(spec2d)
    path = fr.drift([1.1, spec2d["response"]["defaults"]["y_start"]])
    keep = np.unique(np.concatenate(([0, len(path.t) - 1],
                                     np.random.default_rng(0).choice(len(path.t), 300))))
    mine = ff.Path(path.t[keep], path.p[keep], "")      # no landing information
    i = fr.ramo(mine, "w", offsets=[0])[0]
    q = fr.weighting("w", mine.p[[0, -1]], 0)
    assert i.sum() * 0.1 == pytest.approx(q[1] - q[0], abs=1e-12)
    # with it, the charge ends exactly on 1 (its own wire) or 0
    landed = ff.Path(path.t[keep], path.p[keep], path.landed, path.index)
    for o in (-1, 0, 1):
        i = fr.ramo(landed, "w", offsets=[o])[0]
        end = 1.0 if o == path.index else 0.0
        assert i.sum() * 0.1 == pytest.approx(end - fr.weighting("w", mine.p[0], o), abs=1e-12)


# --------------------------------------------------------------------------
# emitted code: Python, C++, JavaScript agree
# --------------------------------------------------------------------------


def _node():
    return os.environ.get("FIREP_NODE") or shutil.which("node")


DRIVERS = {
    "python": """
import sys, numpy as np
sys.path.insert(0, '.')
from m import model as fr
for p in np.loadtxt('pts.txt'):
    g = fr.potential('drift').grad(p)
    print(*(repr(float(v)) for v in (fr.potential('drift').value(p), g[0], g[1], fr.weighting('u', p, 1))))
path = fr.drift([1.0, fr.y_start()])
for c in fr.ramo(path, 'w', [-1, 0, 1]):
    print(' '.join(repr(float(v)) for v in c[::7]))
""",
    "javascript": """
import { model as fr } from './m.mjs';
import { readFileSync } from 'fs';
for (const l of readFileSync('pts.txt', 'utf8').trim().split('\\n')) {
  const p = l.trim().split(/\\s+/).map(Number), g = fr.potential('drift').grad(p);
  console.log([fr.potential('drift').value(p), g[0], g[1], fr.weighting('u', p, 1)].map(v => v.toPrecision(17)).join(' '));
}
const path = fr.drift([1.0, fr.defaults.y_start]);
for (const c of fr.ramo(path, 'w', [-1, 0, 1]))
  console.log(Array.from(c).filter((_, i) => i % 7 === 0).map(v => v.toPrecision(17)).join(' '));
""",
    "cpp": """
#include "m.hpp"
#include <cstdio>
#include <fstream>
int main() {
  auto& fr = m::model();
  std::ifstream in("pts.txt"); double x, y;
  while (in >> x >> y) {
    firep_function::Point p{x, y, 0}; auto g = fr.potential("drift").grad(p);
    std::printf("%.17g %.17g %.17g %.17g\\n", fr.potential("drift").value(p), g[0], g[1], fr.weighting("u", p, {1, 0}));
  }
  auto path = fr.drift({1.0, fr.y_start(), 0});
  for (auto& c : fr.ramo(path, "w", {{-1, 0}, {0, 0}, {1, 0}})) {
    for (size_t i = 0; i < c.size(); i += 7) std::printf("%.17g ", c[i]);
    std::printf("\\n");
  }
}
""",
}


def _run(language, spec, pts, tmp):
    (tmp / "pts.txt").write_text("\n".join(f"{float(x)!r} {float(y)!r}" for x, y in pts) + "\n")
    out = emit.SUFFIX[language]
    emit.write(spec, str(tmp / ("m" + out)), language, name="m")
    if language == "python":
        (tmp / "drv.py").write_text(DRIVERS["python"])
        cmd = [sys.executable, "drv.py"]
    elif language == "javascript":
        (tmp / "drv.mjs").write_text(DRIVERS["javascript"])
        cmd = [_node(), "drv.mjs"]
    else:
        (tmp / "drv.cpp").write_text(DRIVERS["cpp"])
        cxx = shutil.which("g++") or shutil.which("clang++")
        subprocess.run([cxx, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-o", "drv",
                        "drv.cpp"], cwd=tmp, check=True)
        cmd = ["./drv"]
    r = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    txt = r.stdout
    return [np.array(line.split(), float) for line in txt.strip().splitlines()]


@pytest.mark.parametrize("language", ["cpp", "javascript"])
def test_emitted_languages_agree_with_python(cm, spec2d, tmp_path, language):
    if language == "javascript" and not _node():
        pytest.skip("no node")
    if language == "cpp" and not (shutil.which("g++") or shutil.which("clang++")):
        pytest.skip("no C++ compiler")
    pts = _points(cm, 20)
    (tmp_path / "py").mkdir()
    (tmp_path / "other").mkdir()
    ref = _run("python", spec2d, pts, tmp_path / "py")
    got = _run(language, spec2d, pts, tmp_path / "other")
    assert len(ref) == len(got)
    for a, b in zip(ref, got):
        assert np.allclose(a, b, rtol=1e-11, atol=1e-11)


def test_emitted_python_is_self_contained(spec2d, tmp_path):
    path = tmp_path / "standalone.py"
    emit.write(spec2d, str(path), name="toy")
    mod_spec = importlib.util.spec_from_file_location("standalone", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    assert mod.toy is mod.model
    assert mod.model.potential("drift").value([0.3, 50.0]) == pytest.approx(
        ff.FieldResponse(spec2d).potential("drift").value([0.3, 50.0]), abs=1e-12)


def test_emit_rejects_a_bad_name_and_language(spec2d):
    with pytest.raises(ValueError, match="identifier"):
        emit.emit(spec2d, "cpp", name="not-a-name")
    with pytest.raises(ValueError, match="language"):
        emit.language_of("model.f90")


# --------------------------------------------------------------------------
# emitted code for crossed wires, slices and strips: Python, C++, JavaScript agree
# --------------------------------------------------------------------------
#
# Each driver reads cfg.json (points, electrodes, starts, and which response)
# and prints one line per quantity: R (the response's name, weight and the
# spec's names), V (drift potential and gradient), W / w (weightings, all
# offsets at once and one at a time), C (every column of a multi-RHS
# potential), P (landed, index, path length, end time and point) and I (the
# currents of each sensor).

FN_DRIVERS = {
    "python": """
import sys, json, numpy as np
sys.path.insert(0, '.')
import m
cfg = json.load(open('cfg.json'))
fr = m.model if cfg['which'] is None else m.response(cfg['which'])
f = lambda v: repr(float(v))
idx = lambda i: 'none' if i is None else (' '.join(str(int(a)) for a in i) if isinstance(i, tuple) else str(int(i)))
print('R', fr.name, f(fr.weight), *fr.names)
V = fr.potential(cfg['drift'])
for p in cfg['points']:
    print('V', f(V.value(p)), *map(f, V.grad(p)))
for name, offs in cfg['weights']:
    for row in fr.weightings(name, np.array(cfg['points'], float), offs).T:
        print('W', *map(f, row))
    for p in cfg['points']:
        print('w', *(f(fr.weighting(name, p, o)) for o in offs))
for pn in cfg['columns']:
    for p in cfg['points']:
        print('C', *map(f, np.atleast_1d(fr.potential(pn).value(p))))
for p0 in cfg['starts']:
    path = fr.drift(p0)
    print('P', path.landed, idx(path.index), len(path.t), f(path.t[-1]), *map(f, path.p[-1]))
    for name in cfg['ramo']:
        for c in fr.ramo(path, name):
            print('I', *map(f, c))
""",
    "javascript": """
import { model, response } from './m.mjs';
import { readFileSync } from 'fs';
const cfg = JSON.parse(readFileSync('cfg.json', 'utf8'));
const fr = cfg.which === null ? model : response(cfg.which);
const f = (v) => v.toPrecision(17), out = [];
out.push(['R', fr.name, f(fr.weight), ...fr.names].join(' '));
const V = fr.potential(cfg.drift);
for (const p of cfg.points) out.push(['V', f(V.value(p)), ...V.grad(p).map(f)].join(' '));
for (const [name, offs] of cfg.weights) {
  const W = fr.weightings(name, cfg.points, offs);
  cfg.points.forEach((_, i) => out.push(['W', ...W.map((r) => f(r[i]))].join(' ')));
  for (const p of cfg.points) out.push(['w', ...offs.map((o) => f(fr.weighting(name, p, o)))].join(' '));
}
for (const c of cfg.columns) for (const p of cfg.points) out.push(['C', ...fr.potential(c).value(p).map(f)].join(' '));
for (const s of cfg.starts) {
  const path = fr.drift(s);
  const idx = path.index === null ? 'none' : Array.isArray(path.index) ? path.index.join(' ') : String(path.index);
  out.push(['P', path.landed, idx, path.t.length, f(path.t[path.t.length - 1]), ...path.p[path.p.length - 1].map(f)].join(' '));
  for (const n of cfg.ramo) for (const c of fr.ramo(path, n)) out.push(['I', ...Array.from(c).map(f)].join(' '));
}
console.log(out.join('\\n'));
""",
    "cpp": """
#include "m.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
using namespace firep_function;
static Point pt(const Json& j) { return {j[0].d(), j[1].d(), j.size() > 2 ? j[2].d() : 0.0}; }
static void num(double v) { std::printf(" %.17g", v); }
int main() {
  std::ifstream in("cfg.json");
  std::stringstream ss;
  ss << in.rdbuf();
  Json cfg = Json::parse(ss.str());
  FieldResponse fr = !cfg.has("which") ? m::model()
                   : cfg["which"].kind == Json::String ? m::response(cfg["which"].str)
                   : m::response(std::size_t(cfg["which"].d()));
  std::printf("R %s", fr.name.c_str());
  num(fr.weight);
  for (auto& n : fr.names) std::printf(" %s", n.c_str());
  std::printf("\\n");
  const Potential& V = fr.potential(cfg["drift"].str);
  std::vector<Point> pts;
  for (auto& p : cfg["points"].arr) pts.push_back(pt(p));
  for (auto& p : pts) {
    std::printf("V");
    num(V.value(p));
    Point g = V.grad(p);
    for (int i = 0; i < fr.dim; ++i) num(g[i]);
    std::printf("\\n");
  }
  for (auto& w : cfg["weights"].arr) {
    std::vector<Offset> o;
    for (auto& v : w[1].arr) o.push_back(v.kind == Json::Array ? Offset{int(v[0].d()), int(v[1].d())} : Offset{int(v.d()), 0});
    auto W = fr.weightings(w[0].str, pts, o);
    for (size_t i = 0; i < pts.size(); ++i) {
      std::printf("W");
      for (auto& r : W) num(r[i]);
      std::printf("\\n");
    }
    for (auto& p : pts) {
      std::printf("w");
      for (auto& oo : o) num(fr.weighting(w[0].str, p, oo));
      std::printf("\\n");
    }
  }
  for (auto& c : cfg["columns"].arr)
    for (auto& p : pts) {
      std::printf("C");
      for (double v : fr.potential(c.str).values(p)) num(v);
      std::printf("\\n");
    }
  bool pads = dynamic_cast<const Pads*>(&fr.absorber()) != nullptr;
  for (auto& s : cfg["starts"].arr) {
    Path path = fr.drift(pt(s));
    std::printf("P %s", path.landed.c_str());
    if (!path.index) std::printf(" none");
    else if (pads) std::printf(" %d %d", (*path.index)[0], (*path.index)[1]);
    else std::printf(" %d", (*path.index)[0]);
    std::printf(" %zu", path.t.size());
    num(path.t.back());
    for (int i = 0; i < fr.dim; ++i) num(path.p.back()[i]);
    std::printf("\\n");
    for (auto& n : cfg["ramo"].arr)
      for (auto& c : fr.ramo(path, n.str)) {
        std::printf("I");
        for (double v : c) num(v);
        std::printf("\\n");
      }
  }
}
""",
}


def _near_rows(planes, rng, dim):
    """Two points per wire plane within 0.5 mm of one of its wires (and of
    its height, so the near-field series is used)."""
    pts = []
    for P in planes:
        a = np.radians(P["angle"])
        for _ in range(2):
            j = int(rng.integers(-3, 4))
            d = rng.uniform(0.1, 0.45) * rng.choice([-1, 1])
            z = rng.uniform(-10, 10) if dim == 3 else 0.0
            x = (P["offset"] + j * P["pitch"] + d + z * np.sin(a)) / np.cos(a)
            pts.append([x, P["y"] + rng.uniform(-0.45, 0.45)] + ([z] if dim == 3 else []))
    return pts


def _fn_config(case, spec, which):
    rng = np.random.default_rng(7)
    r = (spec.get("responses") or [spec["response"]])[0]
    dim = r["dim"]
    tz = (lambda s: [float(rng.uniform(-s, s))]) if dim == 3 else (lambda s: [])
    if case in ("crossed", "slices"):
        pts = [[float(rng.uniform(-10, 10)), float(rng.uniform(-3, 40))] + tz(10) for _ in range(6)]
        pts += _near_rows(r["absorbers"]["planes"], rng, dim)
        starts = ([[0.3, 25.0, 0.7], [-1.9, 25.0, 2.2], [2.5, 25.0, -4.0]] if dim == 3
                  else [[0.3, 25.0], [1.7, 25.0], [-2.2, 25.0]])
    else:
        pts = [[float(rng.uniform(-5, 5)), float(rng.uniform(-1.9, 20))] + tz(3) for _ in range(6)]
        # within 0.5 mm of the strip layers (y = 0, 1.5), and inside the board
        pts += [[float(rng.uniform(-3, 3)), y] + tz(3) for y in (0.2, -0.3, 1.3, 1.8, 0.75)]
        starts = ([[0.3, 6.0, 0.2], [1.1, 6.0, -0.4], [-0.6, 6.0, 0.9]] if dim == 3
                  else [[0.3, 6.0], [1.1, 6.0], [-0.6, 6.0], [0.52, 6.0]])
    els = r["electrodes"]
    return dict(which=which, drift=r["drift"], points=pts, starts=starts,
                weights=[[e["name"], e["offsets"]] for e in els],
                columns=[e["weighting"] for e in els if (e.get("map") or {}).get("kind") == "columns"],
                ramo=[e["name"] for e in els])


def _fn_run(language, spec, cfg, tmp):
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "cfg.json").write_text(json.dumps(cfg))
    emit.write(spec, str(tmp / ("m" + emit.SUFFIX[language])), language, name="m")
    drv = {"python": "drv.py", "javascript": "drv.mjs", "cpp": "drv.cpp"}[language]
    (tmp / drv).write_text(FN_DRIVERS[language])
    if language == "python":
        cmd = [sys.executable, drv]
    elif language == "javascript":
        cmd = [_node(), drv]
    else:
        cxx = shutil.which("g++") or shutil.which("clang++")
        subprocess.run([cxx, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-o", "drv", drv],
                       cwd=tmp, check=True)
        cmd = ["./drv"]
    r = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return [line.split() for line in r.stdout.strip().splitlines()]


def _fn_compare(ref, got, rtol=1e-10):
    """Labels, indices and path lengths exactly; numbers to ``rtol`` of the
    largest magnitude on their line.  Returns the worst relative difference."""
    assert len(ref) == len(got)
    worst = 0.0
    for a, b in zip(ref, got):
        assert a[0] == b[0] and len(a) == len(b), (a[:8], b[:8])
        fa, fb = [], []
        for x, y in zip(a[1:], b[1:]):
            try:
                int(x)                             # an index or a count
            except ValueError:
                try:
                    fa.append(float(x))            # a number
                    fb.append(float(y))
                    continue
                except ValueError:
                    pass                           # a label
            assert x == y, (a[:8], b[:8])
        if fa:
            fa, fb = np.array(fa), np.array(fb)
            scale = max(np.abs(fa).max(), 1e-3)
            d = np.abs(fa - fb).max() / scale
            assert d <= rtol, (a[0], d, a[:8], b[:8])
            worst = max(worst, d)
    return worst


FN_CASES = [("crossed", None), ("slices", None), ("slices", 1), ("slices", "slice1"),
            ("strips2", None), ("strips3", None)]


@pytest.fixture(scope="module")
def fn_specs():
    import _export_fixtures as F
    built = {}

    def get(case):
        if case not in built:
            fn = dict(crossed=F.crossed_spec, slices=F.slices_spec,
                      strips2=lambda: F.strips_spec(2), strips3=lambda: F.strips_spec(3))[case]
            built[case] = fn()[0]
        return built[case]
    return get


@pytest.fixture(scope="module")
def fn_reference(fn_specs, tmp_path_factory):
    done = {}

    def get(case, which):
        if (case, which) not in done:
            spec = fn_specs(case)
            cfg = _fn_config(case, spec, which)
            done[case, which] = cfg, _fn_run("python", spec, cfg, tmp_path_factory.mktemp(f"{case}-py"))
        return done[case, which]
    return get


@pytest.mark.parametrize("language", ["cpp", "javascript"])
@pytest.mark.parametrize("case,which", FN_CASES)
def test_emitted_functional_runtimes_agree(fn_specs, fn_reference, tmp_path, case, which, language):
    if language == "javascript" and not _node():
        pytest.skip("no node")
    if language == "cpp" and not (shutil.which("g++") or shutil.which("clang++")):
        pytest.skip("no C++ compiler")
    cfg, ref = fn_reference(case, which)
    if which is not None:                      # the second slice, by index or by name
        assert ref[0][:3] == ["R", "slice1", "0.5"]
    got = _fn_run(language, fn_specs(case), cfg, tmp_path)
    _fn_compare(ref, got)


def test_slices_select_a_response(fn_specs):
    spec = fn_specs("slices")
    a, b = ff.FieldResponse(spec), ff.FieldResponse(spec, "slice1")
    assert (a.names, a.name, b.name, b.weight) == (["slice0", "slice1"], "slice0", "slice1", 0.5)
    assert ff.FieldResponse(spec, 1).r["drift"] == b.r["drift"] == "drift@1"
    assert b.drift_V is b.potentials["drift@1"]
    p0 = [0.3, 25.0]
    pa, pb = a.drift(p0), b.drift(p0)
    assert pa.landed == pb.landed == "w" and len(pa.t) != len(pb.t)


# --------------------------------------------------------------------------
# 3D: pixels
# --------------------------------------------------------------------------


def _sheet(kind, N, pcb=None):
    arr = X.PadArray(pitch=4.4, ncell=N, shape=X.PadShape("rounded_square", 1.9, 0.4),
                     y_pad=(10.0, 10.1), top=40.0, pcb=pcb)
    grid, modes = (221, 22) if N == 1 else (331, 33)
    ii, jj, own, _ = X.pad_nodes(arr, grid, 1500, np.random.default_rng(1))
    ssl = X.SpectralSingleLayer(arr, kind, modes, grid, [(0, 0), (0, 0, 0.1)], nodes=(ii, jj))
    target = np.zeros(len(own)) if kind == "drift" else (own == len(arr.pad_centres()) // 2) * 1.0
    off = -1000.0 if kind == "drift" else 0.0
    coef, _, _ = X.fit_on_nodes(ssl, target, off)
    return X.SheetPotential.from_fit(ssl, coef, off)


@pytest.mark.parametrize("pcb", [None, 4.0])
def test_slab_cosine_matches_the_sheet_potential(pcb):
    d, w = _sheet("drift", 1, pcb), _sheet("weighting", 3, pcb)
    fr = ff.FieldResponse(S.pixel_spec(d, w))
    rng = np.random.default_rng(2)
    p = np.column_stack((rng.uniform(-2.2, 2.2, 30), rng.uniform(9.0, 39, 30), rng.uniform(-2.2, 2.2, 30)))
    v, g = d.evaluate(torch.tensor(p, dtype=DT), grad=True)
    assert np.allclose(fr.potential("drift").value(p), v.numpy(), atol=1e-9)
    assert np.allclose(fr.potential("drift").grad(p), g.numpy(), atol=1e-6)
    assert np.allclose(fr.weighting("pad", p, (0, 0)), w.evaluate(torch.tensor(p, dtype=DT)).numpy(),
                       atol=1e-12)
    path = fr.drift([0.5, 35.0, 0.3])
    assert path.landed == "pad"
    assert path.p[-1, 1] == pytest.approx(10.1)


# --------------------------------------------------------------------------
# WCT
# --------------------------------------------------------------------------


def _table(ni=6, nw=5, nt=8, pitch=5.0):
    rng = np.random.default_rng(4)
    return dict(impact=np.linspace(0, pitch / 2, ni), offsets=np.arange(nw) - nw // 2,
                current=rng.normal(size=(3, nw, ni, nt)), time=(np.arange(nt) + 0.5) * 0.1)


def test_wct_layout_and_units():
    a = _table()
    fr = wct.build(a, ["u", "v", "w"], dict(u=10.0, v=5.0, w=0.0), 100.0, 1.6, nticks=10)
    F = fr["FieldResponse"]
    assert F["period"] == pytest.approx(100.0) and F["speed"] == pytest.approx(1.6e-3)
    w = F["planes"][2]["PlaneResponse"]
    assert w["planeid"] == 2 and w["location"] == 0.0 and len(w["paths"]) == 5 * 6
    # wire region n = 1, k = 0: pitchpos n p - p/2, the electron at p/2 seen by wire 1
    path = w["paths"][(1 + 2) * 6 + 0]["PathResponse"]
    assert path["pitchpos"] == pytest.approx(2.5)
    cur = path["current"]["array"]["elements"]
    assert len(cur) == 10 and cur[-1] == 0.0
    assert np.allclose(cur[:8], a["current"][2, 3, 5] * wct.FIREP_TO_WCT)


def test_wct_round_trip(tmp_path):
    fr = wct.build(_table(), ["u", "v", "w"], dict(u=10.0, v=5.0, w=0.0), 100.0, 1.6)
    wct.write(str(tmp_path / "fr.json.bz2"), fr)
    assert wct.read(str(tmp_path / "fr.json.bz2")) == fr


# --------------------------------------------------------------------------
# tred
# --------------------------------------------------------------------------


@pytest.mark.parametrize("npp", [4, 5])
def test_tred_wire_tensor_layout(npp):
    pitch, nw, nt = 5.0, 3, 6
    imp = tred.impacts(pitch, npp)
    rng = np.random.default_rng(1)
    cur = rng.normal(size=(nw, len(imp), nt))
    offsets = np.arange(nw) - 1
    R_ = tred.wire_tensor(cur, offsets, imp, pitch, npp)
    assert R_.shape == (nw * npp, nt)
    h = pitch / npp
    for k in range(nw):
        o = k - 1
        for j in range(npp):
            d = (j - 0.5 * (npp - 1)) * h
            i = int(np.argmin(np.abs(imp - abs(d))))
            if d > 1e-9:
                assert np.allclose(R_[k * npp + j], cur[o + 1, i])
            elif d < -1e-9:  # the mirror image
                assert np.allclose(R_[k * npp + j], cur[-o + 1, i])
    # mirror symmetry of the whole tensor
    assert np.allclose(R_, R_[::-1])


def test_tred_needs_the_right_impacts():
    with pytest.raises(ValueError, match="no impact"):
        tred.wire_tensors(dict(_table(), pitch=5.0), ["u", "v", "w"], 10)


def test_ndlar_to_tred_matches_tred_itself():
    here = os.path.dirname(__file__)
    sys.path.insert(0, os.path.join(here, "..", "reference", "tred", "src"))
    try:
        from tred.response import ndlarsim
    except Exception:  # pragma: no cover
        pytest.skip("tred is not available")
    finally:
        sys.path.pop(0)
    raw = np.random.default_rng(0).normal(size=(6, 6, 5)).astype(np.float32)
    assert np.allclose(tred.ndlar_to_tred(raw, 4), ndlarsim(raw, (6, 6), 4).numpy())
