# diffusion-from-data

How to measure the longitudinal diffusion constant D_L in SBND from the
widths of collection-plane pulses of isochronous muons, and how to recover
it from simulation, for different run conditions and geometry models of the
anode (aligned 2D, phase slices, full 3D, and Wire-Cell's Garfield
response).  Three methods: widths of raw ADC pulses, widths after signal
processing, and a forward function of width against diffusion.

The tech note is `note/dfd.pdf`; the plan, decisions and open questions are
in `design.md`.

    snakemake -j4 note --resources gpu=2     # everything, then the PDF

`config.yaml` names a GPU-capable PyTorch (`python`), the runs, the geometry
models and the simulated transport.

| script | what |
|---|---|
| `scripts/sbnd.py` | SBND geometry, runs, LAr transport (Walkowiak, Li et al.), Wire-Cell electronics |
| `scripts/fr.py` | per-electron collection responses for one geometry model and run (`--basis thin`: no dipoles) |
| `scripts/forward.py` | isochronous-track forward model, width estimators, 1D deconvolution |
| `scripts/scan.py` | widths against drift distance; D_L from methods 1-3 |
| `scripts/shape.py` | method-1 intercepts of response variants (geometry, ground plane, thin wire) across the cathode-HV runs |
| `scripts/biasscan.py` | fields and electron losses along a line in (U, V) bias space |
| `scripts/fig_*.py` | figures, tables and LaTeX macros for the note |
