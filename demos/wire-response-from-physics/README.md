# wire-response-from-physics

A technical note (`note/wrfp.pdf`) on the method firep uses to solve Laplace's
equation for wire field responses: an exactly harmonic analytic basis `B_c`
fitted by least squares, plus a SIREN trained on the Laplace residual and the
boundary errors.  It covers four geometry models (aligned 2D, phase slices,
crossed planes, full 3D) with the nominal ProtoDUNE biases, and measures
errors, network size, activation functions, the dependence on the periodic
cell, parameterised solutions and compute cost.

    snakemake -j4 --resources gpu=4 note      # everything, then the PDF

`config.yaml` names a GPU-capable PyTorch (`python`).  The benchmark rules
(`bench`, `bench_overhead`) take every GPU slot and wait for a quiet machine;
run them alone.

| script | what |
|---|---|
| `scripts/wrp2d.py` | train/evaluate a 2D solve (aligned or phase slice; drift or weighting) |
| `scripts/wrp3d.py` | train/evaluate a 3D solve (crossed or full 3D) with a SIREN correction |
| `scripts/lsq2d.py` | least-squares refit of `B_c` from a 2D checkpoint |
| `scripts/sym_full3d.py`, `sym_converge.py` | weighting cell size studies |
| `scripts/param.py` | parameterised (floating W) example |
| `scripts/bench.py`, `bench_overhead.py` | compute benchmark |
| `scripts/fig_*.py` | figures and LaTeX macros for the note |
