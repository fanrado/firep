import os

import numpy as np
import pytest
import yaml

from firep import pixel_config as pc
from firep.config import ConfigError

EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "examples", "pixel-larpix-v2a.yaml")


def test_defaults_are_larpix_v2a():
    cfg = pc.load(None)
    assert cfg.cathode_voltage == pytest.approx(-7535.0)
    assert cfg.y_bottom == pytest.approx(9.9)
    assert cfg.y_cathode == pytest.approx(160.6)
    assert cfg.temperature == 87.0
    # the resolution of the LArPix-v2a comparison with pochoir
    assert cfg.resolution("drift") == (1761, 88, 20000)
    assert cfg.resolution("weighting") == (2201, 220, 40000)


def test_example_file_matches_defaults():
    assert pc.to_dict(pc.load(EXAMPLE)) == pc.default_dict()


def test_pad_array():
    arr = pc.load(None).pad_array(5)
    assert arr.y_pad == pytest.approx((9.9, 10.0))
    assert arr.top == pytest.approx(160.6)
    assert arr.pcb == 0.0
    assert (arr.shape.kind, arr.shape.half, arr.shape.radius) == ("rounded_square", 1.75, 0.7)
    assert arr.width == pytest.approx(22.0)
    # a thickness of 0 is a single sheet on the pixel plane
    thin = pc.load(None, ("pixel_plane.thickness=0",)).pad_array(1)
    assert thin.y_pad == pytest.approx(9.9)


def test_partial_file_and_overrides(tmp_path):
    p = tmp_path / "chip.yaml"
    p.write_text(yaml.safe_dump({"drift": {"distance": 100.0, "field": 1000.0},
                                 "chip": {"pitch": 4.0, "pixel_size": 3.0}}))
    cfg = pc.load(str(p), ("drift.temperature=89",))
    assert cfg.cathode_voltage == pytest.approx(-10000.0)  # 100 V/mm over 100 mm
    assert cfg.y_cathode == pytest.approx(9.9 + 100.0)
    assert cfg.chip.chamfer_radius == 0.7  # default kept
    assert cfg.temperature == 89
    assert cfg.resolution("drift")[:2] == (1601, 80)
    assert cfg.resolution("weighting")[:2] == (2001, 200)


def test_larpix_v2b():
    cfg = pc.load(os.path.join(os.path.dirname(EXAMPLE), "pixel-larpix-v2b.yaml"))
    assert cfg.y_cathode == pytest.approx(45.7 + 302.7)  # the detector's total length
    assert cfg.cathode_voltage == pytest.approx(-15135.0)
    assert (cfg.chip.pitch, cfg.chip.pixel_size, cfg.chip.chamfer_radius) == (3.87, 2.0, 0.4)
    assert cfg.temperature == 87.3
    assert len(cfg.quadrant_launches()) == 625


@pytest.mark.parametrize("sets", [
    ("chip.pixel_size=4.4",),           # no gap
    ("chip.chamfer_radius=2.0",),       # beyond half the pixel
    ("drift.field=-500",),
    ("drift.distance=0",),
    ("pixel_plane.thickness=-0.1",),
    ("numerics.weighting_pads=4",),
    ("numerics.drift.modes=fine",),
    ("chip.colour=red",),               # unknown key
])
def test_rejects_bad_configs(sets):
    with pytest.raises(ConfigError):
        pc.load(None, sets)


def test_small_solve_meets_boundaries():
    """A coarse drift solve of a small chip: the pads sit near 0 V, the cathode at -E d."""
    torch = pytest.importorskip("torch")
    cfg = pc.load(None, ("drift.distance=20", "numerics.drift.grid=441",
                         "numerics.drift.modes=30", "numerics.drift.nodes=3000"))
    field, info = pc.solve(cfg, "drift", device="cpu", log=lambda *_: None)
    assert info["rms"] < 1.0  # V, held out, against a 1000 V cathode
    xyz = torch.tensor([[0.0, cfg.y_cathode, 0.0], [0.0, cfg.y_top, 0.0], [2.2, 15.0, 2.2]],
                       dtype=torch.float64)
    v = field.evaluate(xyz).numpy()
    assert v[0] == pytest.approx(cfg.cathode_voltage, abs=1e-6)
    assert abs(v[1]) < 2.0
    assert cfg.cathode_voltage < v[2] < 0


def test_launch_grids_match_pochoir():
    cfg = pc.load(None)
    loc = cfg.cell_launches()
    assert loc.shape == (100, 2)
    assert sorted(set(np.round(loc[:, 0], 6))) == pytest.approx(
        sorted(((np.arange(10) + 0.5) * 0.44 + 2.2) % 4.4 - 2.2))
    q = cfg.quadrant_launches()
    assert q.shape == (625, 2)  # 25 x 25 over a quadrant of the 5 x 5 domain
    assert q.min() == pytest.approx(0.22) and q.max() == pytest.approx(10.78)
    assert cfg.y_start == pytest.approx(160.5)


def test_step_keys_separate_fields_from_paths():
    a = pc.load(None)
    b = pc.load(None, ("drift.temperature=89", "paths.tick=0.1"))
    assert pc.step_key(a, "drift") == pc.step_key(b, "drift")
    assert pc.step_key(a, "weighting") == pc.step_key(b, "weighting")
    assert pc.step_key(a, "paths") != pc.step_key(b, "paths")
    c = pc.load(None, ("chip.pitch=4.0",))
    assert pc.step_key(a, "drift") != pc.step_key(c, "drift")


def test_cli_chain_small(tmp_path):
    """solve -> paths -> currents through the CLI on a tiny, coarse chip."""
    pytest.importorskip("torch")
    from click.testing import CliRunner

    from firep.cli import main

    sets = ["drift.distance=6", "paths.launches_per_side=2", "paths.n_ticks=200",
            "paths.tick=0.05", "numerics.weighting_pads=3",
            "numerics.drift.grid=221", "numerics.drift.modes=20", "numerics.drift.nodes=1500",
            "numerics.weighting.grid=441", "numerics.weighting.modes=40",
            "numerics.weighting.nodes=3000"]
    opts = sum((["-s", s] for s in sets), [])
    out = str(tmp_path)
    r = CliRunner()
    for step in ("solve", "paths", "currents"):
        res = r.invoke(main, ["pixel", step, *opts, "-o", out, "--device", "cpu"])
        assert res.exit_code == 0, res.output
    cur = np.load(os.path.join(out, "currents.npz"))
    # 3 x 3 domain, 2 launches per side per cell: 3 x 3 over a quadrant
    assert cur["Q"].shape[0] == 9
    # a launch over the centre pixel ends with its whole charge on it
    assert cur["on"][0] and cur["Q"][0, -1] == pytest.approx(1.0)
    # the charge only reaches 1 by the end: the integral of I is Q_end - Q_start
    assert np.allclose(cur["I"].sum(1) * 0.05, cur["Q"][:, -1] - cur["Q"][:, 0])
    res = r.invoke(main, ["pixel", "table", *opts, "-o", out])
    assert res.exit_code == 0, res.output
    arr = np.load(os.path.join(out, "induced_current_e_per_us.npy"))
    assert arr.shape == (9, 199) and np.allclose(arr, cur["I"])
    assert np.allclose(arr.sum(1) * 0.05, cur["Q"][:, -1] - cur["Q"][:, 0])  # e/us x us = e
    # the NDLar / tred response file
    z = np.load(os.path.join(out, "response_larpix-v2a_3x3pixel_tred.npz"))
    assert sorted(z.files) == ["bin_size", "drift_length", "npath", "response", "time_tick"]
    assert z["response"].shape == (3, 3, 199) and np.allclose(z["response"].reshape(9, -1), arr)
    assert z["time_tick"].shape == (1,) and z["time_tick"][0] == pytest.approx(0.05)
    assert z["bin_size"][0] == pytest.approx(4.4 / 2 / 10)        # cm: 4.4 mm pitch, 2 paths
    assert z["drift_length"][0] == pytest.approx(6 / 10)  # cm: drift.distance
    assert z["npath"].dtype == np.int64 and int(z["npath"]) == 2
    # x-major rows: reshape(3, 3, -1)[i, j] is x index i, z index j
    g = cur["launches"].reshape(3, 3, 2)
    assert np.all(np.diff(g[:, 0, 0]) > 0) and np.allclose(g[0, :, 0], g[0, 0, 0])
    assert np.all(np.diff(g[0, :, 1]) > 0)
    # rerunning reuses the saved solves and paths
    res = r.invoke(main, ["pixel", "solve", *opts, "-o", out, "--device", "cpu"])
    assert "reusing" in res.output
