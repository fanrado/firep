"""firep.crossed: the aligned limit is firep's 2D basis; crossed planes fit."""
import numpy as np
import torch

from firep import config as C, crossed as X

CFG = "examples/drift-2d-pdsp.yaml"


def _model(angles):
    torch.set_default_dtype(torch.float64)
    cfg = C.load_with_overrides(CFG, ())
    planes = X.planes_from_config(cfg, angles=angles)
    return X.CrossedField(planes, *X.faces_from_config(cfg))


def test_aligned_fit_and_collection():
    m = _model({})
    err = m.fit(n_per=512, span=10.0)
    assert max(e["rms"] for e in err.values()) < 0.05      # volts
    n = 32
    x = (-0.5 + (np.arange(n) + 0.5) / n) * 4.71
    land = X.drift(m, np.column_stack((x, np.full(n, 30.0), np.zeros(n))))
    assert np.all(land.label == "w")


def test_crossed_fit():
    m = _model({"u": -35.707, "v": 35.707})
    err = m.fit(n_per=512, span=30.0)
    assert max(e["rms"] for e in err.values()) < 0.5


def test_slice_offsets_reference_plane_unshifted():
    m = _model({"u": -35.707, "v": 35.707})
    off = X.slice_offsets(m.planes, "w", 3, 2.5)
    assert abs(off["w"]) < 1e-12 and abs(off["g"]) < 1e-12
