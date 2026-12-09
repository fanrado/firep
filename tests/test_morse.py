"""firep.morse: path sampling, WCT round trip, forward, SP and fits, on
small synthetic tables (the real ones live in git-ignored runs/)."""
from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("scipy")

from firep.export import wct  # noqa: E402
from firep.morse import elec as E  # noqa: E402
from firep.morse import fit as Fi  # noqa: E402
from firep.morse import forward as F  # noqa: E402
from firep.morse import sp as S  # noqa: E402
from firep.morse import tables as T  # noqa: E402

PITCH = 5.0


def toy_table(N=20, omax=4, nt=300, tick=0.1, xdep=True, asym=0.0):
    """A collection-like table: electron at x shares its charge between
    electrodes by a Gaussian in (x - o p), with an x-dependent arrival time.
    ``asym`` breaks the mirror symmetry."""
    offsets = np.arange(-omax, omax + 1)
    xs = (np.arange(N + 1) - N // 2) * PITCH / N
    t = np.arange(nt) * tick
    cur = np.zeros((len(offsets), N + 1, nt))
    for j, x in enumerate(xs):
        share = np.exp(-0.5 * ((x - offsets * PITCH) / (0.35 * PITCH)) ** 2)
        share /= share.sum()
        t0 = 10.0 + (0.8 * abs(x) / PITCH + asym * x / PITCH if xdep else 0.0)
        g = np.exp(-0.5 * ((t - t0) / 0.6) ** 2)
        g /= g.sum() * tick
        cur[:, j] = share[:, None] * g[None, :] * (1.0 + (0.1 * offsets[:, None] * x / PITCH if xdep else 0.0))
    return T.ResponseTable(plane="w", pitch=PITCH, offsets=offsets, current=cur, tick=tick, label="toy")


def test_full_density_point_is_the_table():
    tab = toy_table(asym=0.3)
    sr = T.PathScheme(density=20, make="point").sample(tab)
    assert sr.R.shape == tab.current.shape
    assert np.allclose(sr.R, tab.current)
    assert np.isclose(sr.region_weights().sum(), 1.0)
    assert np.allclose(sr.region_average(), T.exact_region_average(tab))


@pytest.mark.parametrize("d", [1, 2, 4, 5, 10, 20])
def test_region_weights_and_positions(d):
    sr = T.PathScheme(density=d).sample(toy_table())
    assert np.isclose(sr.region_weights().sum(), 1.0)
    assert np.all(np.abs(sr.xm) <= PITCH / 2 + 1e-12)
    # linear sharing reproduces the position for any point in the cell
    X = np.linspace(-7.3, 8.1, 37)
    cells, ks, w = sr.weights(X)
    assert np.allclose(w.sum(axis=1), 1.0)
    xe = cells * PITCH + sr.xm[ks]
    if sr.scheme.apply == "linear":
        assert np.allclose((w * xe).sum(axis=1), X, atol=1e-9)


def test_symmetrize_mirror():
    tab = toy_table(asym=0.4)
    sr = T.PathScheme(density=10, symmetrize=True).sample(tab)
    o = tab.offsets
    for k in range(sr.nm):
        km = sr.nm - 1 - k
        for io in range(len(o)):
            jo = int(np.flatnonzero(o == -o[io])[0])
            assert np.allclose(sr.R[io, k], sr.R[jo, km])


def test_wct_file_round_trip(tmp_path):
    tab = toy_table(asym=0.3)
    imp, cur = wct.symmetric_table(tab.current, tab.offsets, tab.xs, PITCH)
    pr = wct.plane_response("w", cur, tab.offsets, PITCH, 0.0, planeid=2)
    empty = wct.plane_response("u", np.zeros_like(cur), tab.offsets, PITCH, 10.0, planeid=0)
    empty2 = wct.plane_response("v", np.zeros_like(cur), tab.offsets, PITCH, 5.0, planeid=1)
    path = tmp_path / "toy.json.bz2"
    wct.write(str(path), wct.field_response([empty, empty2, pr], 100.0, tab.tick, 1.6))
    wf = T.load_wct_table(str(path), "w")
    assert wf.N == 10
    a = T.PathScheme(density=10).sample(wf)
    b = T.PathScheme.parse("wct").sample(tab)
    assert np.allclose(a.R, b.R, atol=1e-6 * np.abs(b.R).max())
    assert np.allclose(a.region_average(), b.region_average(), atol=1e-6 * np.abs(b.R).max())


def test_average_make_and_presets():
    tab = toy_table()
    s = T.PathScheme.parse("density=5,make=average,apply=nearest")
    assert s.name == "d5-average-nearest"
    sr = s.sample(tab)
    assert sr.nm == 5 and not sr.has_edges
    for name in T.SCHEME_PRESETS:
        if "along" not in name:
            T.PathScheme.parse(name).sample(tab)
    with pytest.raises(ValueError):
        T.PathScheme(density=3).sample(tab)
    with pytest.raises(ValueError):
        T.PathScheme.parse("fine-along").sample(tab)


def test_forward_point_on_path_is_the_path():
    tab = toy_table()
    el = E.Electronics()
    sr = T.PathScheme(density=10).sample(tab)
    k = 7
    dep = F.Depos.make(X=sr.xm[k], T=5.0, Q=1.0)
    fr = F.simulate(dep, sr, el, "fine", wires=(-6, 6))
    k0 = int(round(5.0 / tab.tick))
    for io, o in enumerate(tab.offsets):
        iw = int(np.flatnonzero(fr.wires == o)[0])
        assert np.allclose(fr.current[iw, k0:k0 + tab.nt], sr.R[io, k], atol=1e-10)
    # charge conservation
    tot = fr.current.sum() * tab.tick
    assert np.isclose(tot, tab.current[:, 10 + 2 * (k - 5)].sum() * tab.tick, rtol=1e-6)


def test_wct_time_mode_conserves_charge():
    tab = toy_table()
    el = E.Electronics()
    sr = T.PathScheme.parse("wct").sample(tab)
    dep = F.morse_line(PITCH, 0.3, charge=1.0)
    a = F.simulate(dep, sr, el, "fine", wires=(-6, 6))
    b = F.simulate(dep, sr, el, "wct", wires=(-6, 6))
    assert np.isclose(a.current.sum() * a.tc[1], b.current.sum() * b.tc[1], rtol=1e-6)
    assert np.allclose(a.adc.sum(axis=1), b.adc.sum(axis=1), atol=1e-3 * np.abs(a.adc).max() * a.adc.shape[1])


def test_matched_decon_recovers_filtered_point():
    """x-independent response: SP's average is exact, so deconvolution
    returns the point smeared by the filters alone."""
    tab = toy_table(xdep=False)
    el, fl = E.preset("pdhd")
    fl.wire_col.sigma = 0.0  # no wire filter
    sr = T.PathScheme.parse("fine").sample(tab)
    proc = S.from_sampled(T.PathScheme.parse("wct").sample(tab), el, fl)
    dep = F.morse_line(PITCH, 0.2, charge=1.0, t0=20.0)
    s = proc.deconvolve(F.simulate(dep, sr, el, "wct", wires=(-8, 8)))
    # wct time mode resamples the FR by Fourier, SP picks samples: 1e-5 level
    assert np.isclose(s.sum(), 1.0, rtol=1e-4)
    prof = s.sum(axis=1)
    assert prof[8] > 0.999 * prof.sum()  # all on the start electrode
    w = Fi.wave_peak(s.sum(axis=0))
    expect = 1.0 / (2 * math.pi * fl.time.sigma * el.tick)  # Gaus_wide in ticks
    assert w.peak == 40
    assert abs(w.sigma - expect) / expect < 0.01


def test_wave_peak_and_transverse():
    x = np.arange(60)
    g = Fi.gauss(x, 3.0, 30.2, 2.5)
    w = Fi.wave_peak(g)
    assert abs(w.sigma - 2.5) < 1e-3 and abs(w.mu - 30.2) < 1e-3
    assert abs(Fi.wave_peak(Fi.binned(x, 3.0, 30.2, 0.4)).sigma_binned - 0.4) < 1e-3
    profs = [Fi.gauss(np.arange(21), 1.0, 10.0 + 0.1 * i, 0.8 + 0.1 * i) for i in range(4)]
    out = Fi.transverse_peaks(profs)
    assert [round(p.sigma, 3) for p in out] == [0.8, 0.9, 1.0, 1.1]
    assert all(9 <= p.peak <= 11 for p in out)


def test_morse_summary_on_toy_case():
    tab = toy_table()
    el, fl = E.preset("pdhd")
    sr = T.PathScheme.parse("wct").sample(tab)
    proc = S.from_sampled(sr, el, fl)
    sig = [proc.deconvolve(F.simulate(F.morse_line(PITCH, u, charge=1.0), sr, el, "wct", wires=(-8, 8)))
           for u in F.MORSE_IMPACTS]
    ms = Fi.morse_summary(sig)
    assert 2.0 < ms.smear_long < 4.0
    assert len(ms.chan) == 6
    d = ms.to_dict()
    assert set(d) >= {"smear_long", "smear_tran", "total", "chan", "tick", "extra"}


def test_cli_schemes():
    from click.testing import CliRunner
    from firep.cli import main
    r = CliRunner().invoke(main, ["morse", "schemes"])
    assert r.exit_code == 0 and "wct" in r.output
