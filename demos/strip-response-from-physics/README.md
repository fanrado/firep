# strip-response-from-physics

A technical note (`note/srfp.pdf`) applying firep's analytic-basis + SIREN
method to the strips-and-holes charge-readout planes of the ProtoDUNE
vertical-drift detector.  The analytic part `B_c` is a set of spectral single
layers on the copper of a periodic cell, with the thin-conductor edge factor
built into each density and the rest fitted by matrix-free least squares; the
SIREN is trained on the Laplace residual and the copper errors.  Four models
(2D aligned slots, 2D phase slices, 3D uniform, 3D with FR4 boards, the last
by finite volumes) are compared for errors, network size, electron landing,
weighting-cell size, parameter scans and compute cost.

    snakemake -j4 --resources gpu=4 -- note      # everything, then the PDF

`config.yaml` names a GPU-capable PyTorch (`python`).  The benchmark rule
(`bench_run`) takes every GPU slot and waits for a quiet machine; run it
alone.  Editing a script marks its outputs stale; use
`--rerun-triggers mtime` to rerun only on changed inputs.

| script | what |
|---|---|
| `scripts/pdvd.py` | the PDVD geometry, the four models, building a `firep.strips.SheetStack` |
| `scripts/solve.py` | fit `B_c` for a model and problem; error measures |
| `scripts/fv.py` | finite-volume solver (FR4 model; validation) |
| `scripts/fd2d.py` | 2D finite-difference reference |
| `scripts/train_siren.py` | train the SIREN correction on a fitted basis |
| `scripts/convergence.py` | grid refinement and comparison with FD/FV |
| `scripts/fr4_basis.py` | the bound-charge FR4 basis that was not accurate enough |
| `scripts/landing.py` | trace electrons from the response plane |
| `scripts/symmetry.py` | weighting-cell size study |
| `scripts/param.py` | voltage (superposition) and hole-radius scans |
| `scripts/bench.py` | compute benchmark |
| `scripts/fig_*.py` | figures and LaTeX macros for the note |

The core library is `src/firep/strips.py`.
