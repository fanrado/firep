"""firep.wires3d: modulated rows are exact, harmonic, and reduce to firep 2D."""
import math

import numpy as np
import torch

from firep import config as C, crossed as X, wires3d as W
from firep.crossed import PlaneSpec
from firep.siren import laplacian

torch.set_default_dtype(torch.float64)
YLO, YHI = -4.71, 204.71


def _one_plane(modes, nterms=24, near=256):
    p = PlaneSpec("w", 0.0, 4.71, 0.075, 0.0)
    return W.Wires3D([p], YLO, YHI, 0.0, 0.0, [np.asarray(modes, float)],
                     W.Problem("weighting", "w", 1), nterms=nterms, nterms_near=near,
                     device="cpu")


def test_modulated_row_matches_direct_sum():
    m = _one_plane([[0.4, 0.3]])
    pts = np.array([[0.7, 2.5, 1.1], [-1.9, 8.0, -3.0]])
    cols = m.basis(torch.as_tensor(pts)).numpy()
    k = 2 * math.pi / 4.71
    n = np.arange(-3000, 3001)
    for row, (x, y, z) in zip(cols, pts):
        kap = np.sqrt((n * k + 0.4) ** 2 + 0.3 ** 2)
        g, _ = W._green(torch.as_tensor(kap), torch.full((len(n),), y), 0.0, YLO, YHI)
        F = k * np.exp(1j * 0.3 * z) * np.sum(np.exp(1j * (n * k + 0.4) * x) * g.numpy())
        assert abs(row[3] - F.real) < 1e-8 and abs(row[4] - F.imag) < 1e-8


def test_modulated_rows_are_harmonic():
    m = _one_plane([[0.4, 0.3], [0.0, 1.1]])
    rng = np.random.default_rng(0)
    pts = torch.as_tensor(np.column_stack((rng.uniform(-2, 2, 6), rng.uniform(0.8, 6, 6),
                                           rng.uniform(-5, 5, 6))))
    for c in range(3, m.ncols):
        lap = laplacian(lambda v: m.basis(v)[:, c:c + 1], pts, create_graph=False)
        assert float(lap.abs().max()) < 1e-6


def test_crossed_drift_fit():
    cfg = C.load_with_overrides("examples/drift-2d-pdsp.yaml", ())
    planes = X.planes_from_config(cfg, angles={"u": -35.707, "v": 35.707})
    m = W.Wires3D.for_problem(planes, X.faces_from_config(cfg), W.Problem("drift"),
                              device="cpu")
    err = m.fit(n_per=1500, region=dict(angle=0.0, u=(-20, 20), v=(-20, 20)))
    assert max(e["rms"] for e in err.values()) < 0.05          # volts


def test_beats_are_dropped_and_sources_kept():
    """16 images at the PDHD angle make near-duplicate W modes (beats); the
    exact Bloch modes q = a k / 16 must be the ones kept."""
    cfg = C.load_with_overrides("examples/drift-2d-pdsp.yaml", ())
    planes = X.planes_from_config(cfg, angles={"u": -35.707, "v": 35.707})
    w = next(p for p in planes if p.name == "w")
    k = 2 * math.pi / w.pitch
    n, _ = W.unit_vectors(w.a)
    src = np.array([(2 * math.pi * a / (16 * w.pitch)) * n for a in range(-8, 8)])
    G, orders = W.closure(src, W.reciprocal_vectors(planes), 2.2 * k, 3, with_order=True)
    modes = W.plane_modes(w, G, 2 * math.pi / 150.0, orders)
    flat = modes[np.abs(modes[:, 1]) < 1e-9, 0] / k
    assert np.allclose(np.sort(flat), np.arange(1, 9) / 16.0)
