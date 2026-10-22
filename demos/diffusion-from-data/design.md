# Design: measuring D_L with SBND isochronous muons

## Goal

Understand how to measure the longitudinal diffusion constant D_L with the
Short-Baseline Near Detector (SBND) from the widths of collection-plane
pulses of isochronous cosmic muons; how to recover the simulated D_L from
Wire-Cell simulation; how the answer depends on the run conditions (cathode
voltage, wire biases) and on the geometry model of the anode used for the
field response.  Real data are run by an SBND collaborator; everything here
must therefore end in a recipe plus tables or functions they can apply.

## Questions

1. What does the pulse width measure?  sigma_t^2 = sigma_0^2 + (2 D_L / v^2) t
   assumes one velocity.  Which velocity, and how does the velocity vary
   along the drift paths, especially inside the wire planes?
2. How large are the biases of each width estimator (RMS, Gaussian fit,
   FWHM) on raw ADC pulses (method 1) and on signal-processed pulses
   (method 2)?
3. Can a forward function W(sigma_d) (method 3) give D_L directly from data,
   and how well must the response be known for it to work?
4. How do these depend on the geometry model: aligned 2D, phase slices, full
   3D (from demos/wire-response-from-physics; no crossed planes), and
   Wire-Cell's Garfield response (what SBND uses)?
5. How do they depend on the run: drift field and wire biases?

## Detector model (scripts/sbnd.py, configs/sbnd-drift.yaml)

- Planes U, V, Y at 6, 3, 0 mm; pitch 3 mm; 0.150 mm CuBe wire; U/V at
  +-60 deg to the vertical Y wires (SBND APA paper, arXiv:2002.08424; Wire-Cell
  sbnd-wires-geometry-v0206).
- Biases U -200, V 0, Y +430 V (APA paper table 3).  Cathode -100 kV at
  2016 mm from Y (Wire-Cell geometry: Y at |x| = 2020.5 mm, CPA face at 4.5 mm).
  The firep domain runs to the real cathode, so the drift field and the
  weighting far field are the detector's, not a truncated cell's.
- Mesh behind the APA frame, grounded, 85% transparent (APA paper): its
  distance from Y is NOT published; assumed 3 mm.  **User is obtaining it.**
  It decides transparency: traced losses on U+V are ~9% at 1 mm, 1.4% at
  3 mm, 0 from 6 mm (scripts/fig_meshgap.py); Bunemann passes from 8 mm.
- Lattice registration: with planes at 0, +-60 deg, n_U + n_V = n_Y, so
  delta = o_U + o_V - o_Y (mod p) is translation invariant.  The Wire-Cell
  geometry gives delta = 1.498 mm, measured from U-V wire intersections over
  both faces (pair-wise crossings halfway between Y wires; corrected
  2026-10-21 from 1.588, an offset-mod-pitch estimate with accumulated
  round-off) (U-V crossings midway between Y
  wires).  delta = 0 ("triple") is kept as a comparison run.
- Simulation truth (Wire-Cell SBND simparams): D_L 4.0, D_T 8.8 cm^2/s,
  lifetime 35 ms; electronics 14 mV/fC, Wire-Cell coldelec with Tp 2.2 us
  (peak at 2.58 us), 0.5 us ticks, 12 bits over 1.8 V.  Drift speed: firep
  uses Walkowiak at 88.4 K and the solved field (1.591 mm/us at 496.6 V/cm;
  Wire-Cell's SBND config uses 1.563).

## Approach

Field responses (scripts/fr.py) are per-electron and unaveraged: for every
start position on a grid over one Y pitch (100 points) and one U/V crossing
period P = p/sin 60 along the Y wire (32 heights), the Shockley-Ramo charge
on Y wires at offsets -8..7 (one Bloch supercell) and the field along the
path.  All three geometry models use firep.wires3d's analytic basis (no
network; the wrfp note shows the network adds nothing here).

Forward model (scripts/forward.py): an isochronous track deposits a charge
uniform across the Y pitch, so each wire sees the sum over all offsets.  In
the crossed geometry the lattice symmetry (x + p, z + P/2) ~ (x, z) folds
other cells onto one.  Bulk diffusion (Gaussian in time and in z),
response, electronics, sampling at a random phase.  A sample of tracks at
random heights gives the height-averaged response, which is independent of
D_T.

Methods (scripts/scan.py):
1. raw ADC widths, linear fit of W^2 against drift time.
2. 1D deconvolution with a response R_SP (Garfield by default) and SBND's
   Gaus_wide filter (0.10 MHz), then widths and the same fit.  For a uniform
   line the 2D deconvolution reduces to this (the wire filter passes zero
   wire frequency).
3. forward function W_B(sigma_d) from an analysis response model B; invert
   each measured width to sigma_d, fit sigma_d^2 linearly (free intercept or
   through the origin).

## Stages

- S0 (done, first pass): detector model, three geometry models, forward
  model, noise-free biases of the three methods, velocity along paths, run
  variants (illustrative).
- S1: noise (sbnd-noise-spectra-v1) and realistic hit finding; statistical
  precision per drift bin for a realistic sample size; selection windows
  in theta_xz and in the angle to the Y wires.
- S2: real Wire-Cell simulation and signal processing (SBND config, firep
  responses converted with wire-response-from-data/scripts/firep_to_wct.py)
  to replace the idealised 1D deconvolution: ROI baselines, the DC-zero
  flag, the 2D wire filter, track angles.
- S3: forward function as a deliverable: tables of W(sigma_d) per
  estimator, response model and run; the recipe for the collaborator.
- S4: real data, through a collaborator.

## Decisions taken without the user (revisit)

- Mesh gap 3 mm (unknown).
- Wire-Cell's HfFilter flag (zero DC) is off in the idealised SP: zeroing
  the DC bin alone subtracts a constant over the FFT window, which biases
  widths by -1 to -3%.  Real Wire-Cell restores a baseline per ROI; S2.
- "aligned 2D" keeps all wires stacked (offsets 0), as in the wrfp note and
  presumably the Garfield 2D model.
- hv80 (-80 kV, same biases) stands in for the real run list.

## Garfield provenance (2026-10-20)

wire-cell-data garfield-sbnd-v1 = Yichen Li's cell_sbnd_run.gar run of
2022-04-15 (copy: /nfs/data/1/bviren/garfield-yichen/yichen/garfield-build,
outputs sbnd_run/), committed 2022-04-27.  Every path of U, V, Y matches to
5e-16 with one scale 3056.19 (uA -> WCT units / 2.042 e per electron).
Garfield's per-wire output = "Direct signal" (only the collecting wire) +
"Cross-talk" (induction on all others).  Cell: aligned 2D, 101 wires/plane
over +-15 cm, ground 20 mm below Y, cathode plane 204 mm at -10 kV, tracks
from 100 mm, 6 impacts x 21 readout wires; 89 K global-fit velocity table
(gas deck edited 2023; confirmed by timing and the file's 1.59 mm/us).
firep solving the same cell (run gfgeom) matches timing to 0.3 us and
Gaussian/FWHM widths to 0.5%.  Garfield's larger RMS = slow induction from
the 204 mm cathode and the +-10-wire truncation (2.6% of charge > 5 us
early vs 0.13% in the real geometry); WCT simulation inherits it.

## User answers (2026-10-20)

- SBND's first look used the FWHM of collection waveforms after a
  "goodness" selection; exact hit finding unclear.
- Horizontal muons are tagged by an external scintillator telescope on the
  cryostat; it gives t0 and direction but cannot locate tracks along the
  wire to a fraction of P = 3.46 mm, so use height-averaged responses.
- Mesh gap and run list: being obtained.

## Open questions for the user

- Which SBND runs (cathode voltage, wire biases, dates)?
- Y-to-mesh distance in the SBND APA.
- The "goodness" selection applied to the FWHM widths, and whether the
  FWHM was taken on raw ADC or on processed waveforms.

## DepoFluxSplat (2026-10-21, note Sec. "DepoFluxSplat", scripts/splat.py)

Morse procedure reproduced in this demo's sim+SP (6 equal-weight impacts,
channel sum, wave_peaks-style Gaussian fit in ticks -> smear_long), splat =
Gaussian sigma_d (+) smear_long*T integrated over ticks (GausDesc::binint).
Splat fits return the true D_L exactly; intercept = (smear_long T)^2 + T^2/12
(tick integration).  Splat intercept exceeds sim+SP's by 0.01-0.10 us^2:
T^2/12 (sim+SP output behaves like point samples) plus Morse's equal
weights on the six impacts (ends overweighted vs uniform charge; +0.06 us^2
aligned/3D).  Uniform weighting + no tick integration reproduces sim+SP's
intercept exactly and closes a through-origin fit (4.00 matched).  Splat
cannot show the -2% slope bias of a mismatched SP response.

## Idealised sim and SP (2026-10-21)

The note's "sim", "SP" and "sim+SP" are the idealised versions in
scripts/forward.py (note Sec. 5.1), not Wire-Cell's: no noise, ADC
rounding, baselines, RC response, impact interpolation or electron-count
fluctuations in sim; SP is one 1D FFT deconvolution with Gaus_wide, no
ROIs (Wire-Cell's ROI thresholds are multiples of channel noise RMS, so it
needs a noise floor), no baseline restoration, no 2D wire filter, DC bin
kept.  User: keep the idealised chain for now; full Wire-Cell sim+SP comes
with the work on real data (note Sec. 9).

## Cathode-HV runs (2026-10-22, note Sec. 8)

User: SBND has data at -100, -80, -65, -55 kV (500/400/325/275 V/cm), all
with nominal biases; mesh gap still assumed 3 mm.  Runs nominal, hv80,
hv65, hv55 (config hv_runs).  Garfield runs (scripts/garfield_sbnd.py,
Yichen's cell_sbnd_run.gar with only the cathode voltage changed, her gas
deck + 89 K table, in garfield-sl7.sif; reproduces garfield-sbnd-v1
bit-for-bit at -10 kV); cell cathode chosen for the SBND drift field.
Landing (scripts/landing.py, 20000 electrons): full 3D on V 1.18 -> 0.10%
from -100 to -55 kV; aligned only on U at -100 kV (0.11%); Garfield cell 0;
mesh 0 everywhere.  Methods: biases shrink at low field; 2D intercepts grow
(Garfield +0.41, aligned +0.16 us^2), crossed flat; fixed nominal SP costs
<= ~1% in D_L.
Speed law changed for all runs: Walkowiak (fitted > 0.5 kV/cm) is 4/9/14%
fast at 400/325/275 V/cm; now the 89 K global-fit table (Run.speed).
Bugs fixed: scan.py truth/SP name collision; fr.py TMAX 75 -> 120 us.
