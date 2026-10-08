# Learning a wire field response from (simulated) detector data — design

This demo tests the laser leg of App. A of `docs/siren-for-lartpc.tex`
("Learning the response from detector data") on **ProtoDUNE-HD** (PDHD). An
earlier draft wrongly targeted ProtoDUNE-VD. The PDVD-specific notes about the
response files `protodunevd_FR_*` no longer apply and have been removed.

## The problem

PDHD has four APAs. The first (hardware/online "APA1", WCT **anode 0**; here
just "the bad APA") has its W plane disconnected and electrically floating. W
charges up, acts as an induction plane, and V collects. Online "APA2" (WCT
anode 2) is coplanar with it, side by side in the same drift volume. The
other two APAs face them across the common cathode.

| model | file (`reference/wire-cell-data/`) | role here |
|---|---|---|
| Garfield, nominal APA | `dune-garfield-1d565.json.bz2` | anodes 1–3 |
| Garfield V_W=0, **tuned to data** (MCMC) | `np04hd-garfield-6paths-mcmc-bestfit.json.bz2` | **truth** of the sim-to-sim test |
| Garfield V_W=0, untuned | not yet in hand | the natural prior (stage B2) |
| wires | `protodunehd-wires-larsoft-v1.json.bz2` | geometry |

**Numbering: we always use WCT anode numbers** unless a name is written
"online APAn". From DUNE's channel-map code (`duneprototypes
Protodune/hd/Tool/PdhdChannelRanges.h`): WCT anode 0 = online APA1, 1 = APA3,
2 = APA2, 3 = APA4; anode n owns channels 2560n to 2560n+2559. Anodes 0 and 2
share the x<0 drift volume (0 at low z); 1 and 3 face them across the cathode.
Figure: `note/figs/apa-numbering.pdf` (`apa_numbering` rule).

What we ultimately want is nature's bad-APA response, learned from real data as
a **correction to the Garfield bad-APA model**. The Garfield models are used
here only to evaluate the method in simulation.

### How the truth was made (X. Ning; `others/CM_FieldResponse.pdf`)

- Garfield 2D cell (slide 7): G, U, V, W ("X" on the slide), then M (mesh).
  Pitch and plane gap 4.71 mm, wire diameter 150 µm. Potentials G −665, U −370,
  V 0, W 0, M 0 V. Electrons start 10 cm from W, at **6 impact positions**
  (0 to ½ pitch in steps of 0.1 pitch). The mesh position is not stated; we
  assume y = −4.71 mm with W at 0 (`config.yaml:bad_apa.mesh_y_mm`).
- With V_W = 0, the W signal combines three kinds of path (slide 8): charge
  collected on V (bipolar on W), on W (unipolar), and on the mesh (bipolar).
  The 0.4-pitch path is W-collected and the 0.5-pitch path mesh-collected.
- Changing V_W alone (0 to −100 V) moves the data comparison in the right
  direction but "won't work well" (slides 10–11, 23).
- So the tuned model renormalises the 0.4-pitch path (f₅) and 0.5-pitch path
  (f₆), adds a start point and time-stretch factor per path (slide 14), fits
  all of it to 8 data tracks at different angles by MCMC, and normalises to
  "1 electron collected on V". The best-fit label on slide 15,
  `compare_check_0.01_2.10_1.00_1.90_550`, suggests f₅ ≈ 0.01 (the W-collected
  path almost removed) and f₆ ≈ 2.1 (the mesh path doubled); to be confirmed.

**Consequence: the truth is Garfield plus an empirical, data-driven
correction.** Reweighting two of six paths and stretching them in time is not
the response of any electrostatic configuration. That is exactly the kind of
correction we want the method to learn, and it shapes the tests below.

## Layout

| path | what |
|---|---|
| `design.md` | this file |
| `config.yaml` | every parameter that changes a result |
| `Snakefile` | the recipes; `snakemake -c4 note` rebuilds the note |
| `env.sh` | run-time environment (xerosere WCT install, `WIRECELL_PATH`, python) |
| `scripts/` | `laser.py` (CSV reader), `wires.py` (geometry), `laser_depos.py`, `laser_coverage.py`, `fr_compare.py`, `check-env.sh` |
| `firep/` | firep configs: `bad-apa-drift.yaml` (the bad-APA cell) |
| `cfg/` | WCT Jsonnet for this demo (first on `WIRECELL_PATH`) |
| `inputs/` | files provided by hand (laser CSVs and their source URL) |
| `note/` | the tech note: `wrfd.tex`, `sections/`, generated `figs/` |
| `runs/` | run products, not version controlled |

Every number quoted in the note is a LaTeX macro written by a recipe into
`note/figs/<step>.tex`. The note `\IfFileExists`-includes each step's macros
and section, so it builds at every stage.

**What runs today** (all through `snakemake`):

- S1 `fr_good_bad`, S2 `laser_coverage`, `laser_depos` (497 shots, 2.07 M depos).
- S3 `data` and `sim_prior`: WCT simulation of anodes 0 and 2 via
  `cfg/sim-laser.jsonnet`, about 1.3 s per shot. `frames_data` plots one shot.
- S4 firep: `firep_landing`, `firep_vfloat`, `firep_weight`, `firep_drift`,
  `firep_response`, and `prior`, which writes WCT response files
  (`scripts/firep_to_wct.py`). `fr_bone` compares the B1 pair.
- `snakemake -c4 note` builds the note with all of the above.

S5 (differentiable forward model) and later are skeletons.

## FR names (note Sec. 2.3) and where they live

The note names every field response by provenance letter; use these names in
prose and plots. Recipe/file names map as follows.

| note name | recipe / file |
|---|---|
| G-nom | `good_fr` = `dune-garfield-1d565` |
| G-bad | `bad_untuned_fr` = `np04hd-garfield-6paths` → `runs/prior/garfield-untuned` |
| G-bad-T | `bad_fr` = `np04hd-garfield-6paths-mcmc-bestfit` (hidden truth) |
| P(V_W) | `runs/prior/vw<V>.json.bz2` (e.g. `vw0`, `vw-100`) |
| P(float) | `runs/prior/vwfloat.json.bz2` |
| P_b(V_W; m) | `runs/prior/vw<V>[m<m>]b.json.bz2`, e.g. `vwfloatm4.71b` = P_b(float) |
| X[G-bad-T] | `runs/truth/proj-vwfloat.json.bz2` (hidden; rule `proj_truth`) |
| X[G-bad] | `runs/firep/proj-untuned.json.bz2` (rule `proj_untuned`) |
| L2[T] | `runs/l2/learned-<tag>.json.bz2`: `lbone`→T=P(float), `lbproj`→X[G-bad-T], `lbtwo`→G-bad-T; `…bal` = L2bal |

Reserved letters: D (SIREN direct response), L3 (response residual), LS
(SIREN through a differentiable forward model), P-nom (physics solve of the
nominal APA); real data as target: `[data]`.

## Hidden-truth discipline

`config.yaml:bad_fr` is the truth. Only `data` (which makes the pseudo-data)
and the scoring rules (`fr_good_bad`, `score`) read it. A fit's inputs are the
prior, the depos and `runs/frames/data.npz`. Check with `snakemake --dag fit`.

Knowing the untuned Garfield model and the bad-APA voltages is legitimate: in
the real problem they are the prior. What must stay hidden is the tuned
response and its tuning parameters (f₅, f₆, stretches).

## Evaluating the sim-to-sim tests

From `fr_compare.py` (`note/figs/fr-frgb.tex`). Both files have 126 paths
(21 wires × 6 impacts) at 100 ns, pitch 4.71 mm, response plane 100 mm,
speed 1.565 mm/µs. Median net charge on central-wire paths and peak current:

| | U | V | W |
|---|---|---|---|
| net charge, good | 0.003 | 0.003 | −0.994 |
| net charge, bad (tuned) | 0.003 | −0.999 | 0.002 |
| peak ×10⁻³, good | 0.305 | 0.579 | 4.36 |
| peak ×10⁻³, bad | 0.522 | 3.49 | 0.475 |

### A. Learn the bad APA starting from the good one — ruled out

- **It is not a correction.** V and W swap roles: V's net charge goes 0 → −1 and
  its peak grows sixfold, W goes the other way, U's peak grows 70%. The
  difference is as large as the response. A residual on the nominal response,
  or a SIREN surrogate trained around it, starts no closer than zero, and the
  switch between unipolar and bipolar is out of distribution.
- **It tests the wrong regime.** The real task is a small correction to the
  bad-APA model. The slides now show what that correction looks like, and
  good→bad is nothing like it.
- In a boundary-condition parametrisation it collapses to one voltage
  crossing a transparency threshold. That could be an optional stress test
  (S8), not the demo.

### B. Start from an untuned bad-APA model, recover the tuned one — adopted

The prior has the bad APA's physics (V collects, W floats); the truth adds
the data-driven correction. Three stages:

- **B0 — solver closure.** firep's V_W=0 cell (`firep/bad-apa-drift.yaml`) vs
  the *untuned* Garfield V_W=0 response. This measures the solver floor. firep vs
  Garfield on the nominal APA differs by 1.4–9.6% of peak rms per path at
  0.1 µs (`runs/pdsp/compare.txt`), including a 3.7 µs time-origin shift from
  different drift speeds, so this must be measured, not assumed.
- **B1 — method, exactly representable.** Truth and prior are both firep
  solves, e.g. truth = firep(V_W at its floating equilibrium, below) and prior =
  firep(V_W = 0). This tests identifiability and the fit machinery with no model
  mismatch.
- **B2 — the real question in simulation.** Prior = untuned Garfield V_W=0 (or
  firep V_W=0 if that file can't be had); truth = the tuned bestfit. The
  prior→truth difference is *exactly the correction real data demanded*. The
  learner has to find it from laser ADC waveforms alone.

What the learner is (S6), in order of preference:

1. **Physical parameters with continuous impact position.** θ = (V_W, mesh
   position, maybe wire radius and the U/G potentials), response from firep.
   Hypothesis worth testing: much of the f₅/f₆ reweighting emulates physics
   that 6 impact samples can't resolve. The 0.4–0.5-pitch region is where the
   separatrices between V-, W- and mesh-collection lie, and their positions move
   with V_W. firep's response is continuous in impact, so it can put them where
   the data want. Supporting evidence (`firep bias` scan of V_W): making W more
   negative raises the average field below W (36 → 165 V/cm from 0 to −100 V),
   pushing more electrons to the mesh, and lowers it above W, reversing near
   −136 V. That is the direction of the fit: less W collection (f₅ ≈ 0.01), more
   mesh collection (f₆ ≈ 2).
2. **Physics prior: the floating equilibrium.** A floating W charges until it
   stops collecting electrons. So "V_W = the potential at which W's collected
   fraction → 0" is a self-consistent boundary condition, found by a root-find
   on firep drift traces (`transparency_report` counts where electrons land). It
   replaces a free V_W with a physical constraint, and its value is a
   prediction that can be checked against the fit.
3. **A response-level residual** on top of 1 for what physics can't express
   (the time stretch may be one such term). Keep it small and regularised, and
   report it as the "unexplained" part.

Ramo sum rules are left free and checked afterwards (App. A). Note that the
tuned truth is normalised to one electron on V by construction, and path
reweighting need not respect the zero-sum rule on U and W.

## Findings so far (S3, S4)

**The firep bad-APA cell** (`firep/bad-apa-drift.yaml`, analytic basis only:
exactly harmonic, conductors within 17 mV; seconds per solve).

- At V_W = 0, electrons launched 10 cm from W land on V for 71.5% of impacts,
  on W for 20.4% and on the mesh for 7.6%. The six Garfield paths fall exactly as
  in Ning's slide 8: 0–0.3 pitch on V, 0.4 on W, 0.5 on the mesh.
- Making W more negative closes the W band and widens the mesh band. W first
  collects nothing at **V_W ≈ −46 V** (the floating-equilibrium estimate;
  `firep_vfloat`), where the mesh band peaks at 18.7% (2.5× its V_W = 0
  width). At −100 V the mesh band is back to 7.6%, which may be why Ning found
  −100 V better than 0 V but not good enough.
- The mesh position (−4.71 vs −4.79 mm) changes these fractions by ≤ 0.2%.
- Stagnation line: an impact at exactly x = 0 lies on the line above the
  aligned G/U/V/W wires and ends on G. firep now has `response.impact_nudge`
  (mm, default 0) to launch that path slightly off the line; we use 0.025 mm,
  far below the ~1 mm of transverse diffusion over 10 cm. With it, V_W = 0 gives
  V×4, W×1, mesh×1 on the six paths; the floating equilibrium gives V×5, mesh×1.
- B1 pair (`note/figs/fr-frbone`): the impact-averaged W response goes from net
  −0.14 e (the W-collected band) to pure induction, and W's peak current drops
  from 2.63e-3 to 0.50e-3.
- *Scoring-side observation, not used to choose anything:* the floating-
  equilibrium peaks (U 0.513, V 3.23, W 0.498 ×10⁻³) are close to those of the
  tuned truth (0.522, 3.49, 0.475), and far from V_W = 0 on W (2.63). This
  supports the hypothesis that the MCMC tuning emulates a floating W at its
  equilibrium. The fit must establish this; the peaks alone don't.

**WCT simulation.**

- On anode 0 with the bad-APA response, V is unipolar (~280 ADC on a crossed
  channel) and W bipolar and small (−6 to +15 ADC), as in Ning's data; with the
  nominal response the roles reverse. Anode 2 is normal. Gain 14 mV/fC, no
  noise, no charge fluctuation (a deterministic closed loop).
- Gotcha: `DepoFileSource` aborts on any array in the depo file besides
  `depo_data_N`/`depo_info_N`, so the track table is a separate file.
- Time origin: firep's Walkowiak speed at 500 V/cm is 1.628 mm/µs vs Garfield's
  1.565. So firep responses arrive ~3.7 µs earlier from the 10 cm response
  plane. This is harmless within B1 (firep vs firep); for B2 it is a t0 the fit
  must absorb or that we align explicitly. Seen directly in `frames-data`: both
  firep priors lead the pseudo-data by ~7 ticks. On W, the V_W = 0 prior shows a
  75 ADC collection bump the data lack; the floating prior has the data's
  bipolar shape.

## Findings so far (S6: learner 1 with WCT in the loop)

The simulated ADC is linear in the field response, and learner 1 has only a
few physical parameters, so WCT itself is the forward model. Each trial is a
firep solve, written as a WCT response file, then a WCT simulation of the fit
sample: every 20th shot, 25 shots, anode 0 only, about 20 s. There is no
surrogate, so no closure problem. `scripts/scan_loss.py` computes χ² over
anode 0 with an assumed 3.5 ADC white noise; a common time shift is profiled
via FFT cross-correlation at quarter-tick steps.

- **B1** (pseudo-data from firep at V_W = −46 V): the V_W scan has its minimum
  at −46 V with zero time shift and χ² ≈ 0. It is very sharp (±2 V costs
  Δχ² ≈ 2–4×10⁴), so V_W is identified to ~0.01 V in this noise-free idealisation.
  Model mismatch, not statistics, will set the real limit.
- **B2** (tuned-Garfield pseudo-data), point-sampled firep tables: the fitted time
  shift is 7.25–7.5 ticks, exactly the known drift-speed offset. But the χ²
  landscape is shallow and bumpy, and its residual is dominated by W. U and V
  match well at any V_W. On W the data show a small positive bump and a weak
  slow tail, whereas firep at −46 or −100 V has a negative lobe the data lack.
  The "best" −30 V model is an unphysical compromise: its W-collection bump
  partly fills that lobe.
- The tuned truth's 0.5-pitch (mesh-collected) path has a long, slow positive
  current (slide 28). firep's mesh electrons arrive ~10 µs after V collection;
  Garfield's take ~12–15 µs. A saddle-point explanation is ruled out: at 51
  impacts firep's mesh-band transit is uniform (68.1–68.9 µs over 0.42–0.50
  pitch). Remaining suspects: the region below W (mesh distance, unconfirmed)
  and the low-field drift speed.
- Point sampling misrepresents band edges: at the floating equilibrium the
  0.4-pitch point lands on V, but its 0.35–0.45 bin is ~60% V, 10% W, 30% mesh.
  `firep_to_wct.py --bin-average` builds the six-path table from 51 impacts,
  each path the average over its bin. Prior names now encode variants:
  `vw<V>[m<mesh>][b]`, e.g. `vwfloatm8b`.
- The floating equilibrium, now found by bisection (`--bisect`, to 0.5 V), is
  −45.4 V with the mesh at 4.71 mm, and moves with mesh depth: −57.2 (6 mm),
  −62.4 (8), −64.6 (10), −67.6 (12), −76.3 V (15 mm).
- **B1 again, truth off-grid** (−45.43 V): recovered −45.41 ± 0.01 V.
- **B2 with learner 1 fails on W.** Residual χ² as a fraction of each plane's
  signal χ² (a null model): U 0.6%, V 0.3–0.7%, but W 240–720%. On W every
  physical model does worse than predicting zero. Bin-averaging halves the
  total residual; a deeper mesh (W floating for each depth) makes W worse; the
  best mesh is the shallowest scanned.
- **Why (scoring side, `paths_truth`):** the truth's 0.4- and 0.5-pitch paths,
  the ones the MCMC renormalised and stretched, break the Ramo sum rules. W at
  0.5 pitch carries −0.108 e net, with a slow positive tail still running at the
  window's end; at 0.4 pitch the electron is collected by neither V (+0.002 e) nor
  W (+0.041 e). No electrostatic model reaches that. This is App. A's sum-rule
  diagnostic doing its job: a data-driven correction that violates the sum
  rules is compensating for something that is not the field.
- **Hypothesis for real data (user to judge):** a long W tail with non-zero net
  charge is what a *different AC coupling of the floating W channels* would
  look like (e.g. a changed RC high-pass with no bias resistor). The tuning may
  have absorbed an electronics effect into the field response. If so, learner 1
  should gain a per-plane (W) RC time constant alongside V_W. WCT's PIR already
  takes `long_responses` (RC) per plane trio, so this is a config-level change.

**Correction (after comparing with the untuned file):** the RC hypothesis
above does not survive. `np04hd-garfield-6paths.json.bz2` is the untuned model
(believed V_W = 0; to be confirmed). Fitting tuned(t) ≈ f · untuned(t_s + (t − t_s)/s)
path by path:

- Almost every path: f ≈ 1.02 and s ≈ 0.97–0.98, a global renormalisation fitted
  to ≤ 0.1%. 0.3 pitch: ×1.36, s = 0.80.
- W at 0.5 pitch: ×1.7 with stretch 1.87 about ~62 µs (the "1.90" of the slide-15
  label). A stretched copy of the untuned path, including its abrupt,
  never-closing end.
- W at 0.4 pitch: −0.049 × the untuned W-collection path, a *negative* weight.
- The untuned file's own 0.5-pitch W path already fails to close (net −0.073 e):
  its Garfield drift line stops short of ground. In firep that path closes, and
  the exact symmetry line x = p/2 is not trapped at V_W = 0 or at the floating
  equilibrium. So a missing nudge onto a saddle is not the cause in firep's field;
  it may be a Garfield termination or integration detail (ask X. Ning).

An RC high-pass would pull the net charge toward zero with an exponential tail.
The tuned tail is a plateau that stops exactly where the stretched, truncated
Garfield path ends, which is an artifact signature.

**Is the tuning a composition?** (`project_truth.py`, `proj_truth`,
`proj_untuned`.) Fit each impact bin as a non-negative distribution of electron
starting positions within ±0.1 pitch, with weights shared by every plane and
wire (the same electrons induce all signals), on a 51-impact firep basis, one
global time map, both sides shaped by the cold electronics (raw 0.1 µs
comparisons are dominated by spikes and jitter).

- Tuned truth: bins 0–0.3 pitch are compositions (Σw ≈ 1.00, shaped residuals
  ≲ 1–2%). Bins 0.4 and 0.5 are not: W residual 36–40× and 61–67% of the signal,
  Σw 0.78 and 0.47. There the W paths were rescaled and stretched while V and U
  at the same impacts were left alone, which no set of electrons can produce.
  (Slide 12 says the same factors were applied to V and W; the file doesn't show
  that. Ask.)
- Untuned file on firep at V_W = 0: bins 0–0.4 are compositions (0.4: Σw 1.11,
  W residual 3%); only the non-closing 0.5 path fails (Σw 0.43, 30%).

**B0** (WCT frames from the untuned file vs firep V_W scans): with bin-averaged
tables the minimum is bracketed at **V_W = +2.7 V** (scan to +20 V), consistent
with the untuned file being V_W = 0. Residuals are U 0.6%, V 0.13%, W 28%, the
last largely the 0.5-pitch artifact. Point-sampled tables give a bumpy landscape.

**B2′** (truth = the tuned file projected onto physical compositions, hidden
side, `data_proj`): learner 1 with bin-averaged tables reaches W residual 16%
(vs 244% against the raw tuned file), best V_W ≈ −30 V. The projection is itself
a compromise at 0.4/0.5 pitch, so this is not yet a clean target.

**Proposed next: learner 2, composition weights fitted to ADC.** The simulated
ADC is linear in the composition weights w_k(d), so fitting them to the data is a
non-negative least-squares problem whose columns are WCT simulations of single
basis components. For bins 0.4 and 0.5 with 21 starting positions each, that's
42 WCT runs of ~20 s. This is "learning the response from data" with the
physical constraints built in (sum rules per component, cross-plane
consistency). Against B2′ it is a closure test (the truth is exactly
representable); against the raw tuned truth it finds the physical part of the
tuning, and the leftover is the non-physical remainder.

## Findings so far (S6: learner 2)

Learner 2 fits composition weights w_k(d) ≥ 0 (per impact bin k, over starting
offsets d, shared by all planes and wires) to the ADC. WCT is linear in the
field response, so the model is Σ w_c S_c, with S_c the analog (undigitized)
WCT simulation of one *component* response: all paths zero except bin k,
filled with firep's path for offset d (`component_fr.py`). There are 50
components: d every 0.05 pitch in bins 0–0.3, every 0.01 in bins 0.4 and 0.5,
where the W-landing sliver is ~0.01 pitch wide. Frames are cropped to windows
around the tracks (`l2_crop.py`), and NNLS runs on the Gram matrix with the
data's time shift profiled (`learner2.py`). Analog → ADC is exactly
2¹⁴ / 1.4 V (checked: residual 0.32 ADC rms, i.e. quantisation). Residuals
below are fractions of each plane's signal energy.

| fit | U | V | W |
|---|---|---|---|
| B1 closure (firep point-sampled floating W) | 0.003% | 0.003% | 0.10% |
| **B2′** (physical projection of the tuned truth) | **0.009%** | **0.006%** | **0.21%** |
| B2 (tuned truth) | 0.18% | 0.25% | 76% |
| B2, planes balanced (each χ² / own signal) | 0.63% | 1.2% | 24% |
| held-out, B2′ learned → B2′ | 0.009% | 0.004% | 0.24% |
| held-out, prior → B2′ | 0.98% | 0.83% | 14% |
| held-out, B2 learned → B2 | 0.18% | 0.26% | 78% |
| held-out, prior → B2 | 0.68% | 1.2% | 260% |

- **The method works on a physical target.** B2′ is fitted and predicted on
  held-out shots at the digitisation floor, from 14% (prior) to 0.24% on W.
- **The tuned truth is not the response of any set of electrons.** Even with W
  weighted like U and V, the best composition misses W by 24%, degrades U/V
  ~5×, and the per-bin weights stop summing to one electron.
- **Identifiability:** a track crosses each wire at every impact position, so
  the ADC pins down the response as tracks sample it (close to the
  impact-averaged one), not each impact bin. Ad hoc check: the B2′ learned table
  differs from the truth by 20–100% (shaped rms) bin by bin but 2.5–17% in the
  impact average, while predicting the ADC to 0.01–0.2%. Scoring must be by
  prediction (App. A's third criterion), not table vs table. Separating bins
  needs tracks nearly parallel to a plane's wires, or point sources (³⁹Ar).
- Pitfalls fixed along the way: profile the time shift per reference (firep- vs
  Garfield-timed data); keep the projection's time map shift-only (learner 2
  has no stretch); name components by offset, not list index; symmetrise the
  nudged x = 0 path over mirror wires (`firep_to_wct.py`).

## The laser

The CSVs (`inputs/`, source in the `.url` file) are `;`-separated, one row per
shot. What the data show (`scripts/laser.py` documents the assumptions):

- Timestamps step by 6.25e6 counts: 10 Hz if that is the 62.5 MHz DAQ clock.
  The large run is a 494 s scan of 4946 shots, the small one 20 shots.
- Laser position is given in two frames that differ by a constant translation
  (36.005, 327.837, 234.804) cm. We use the "LArSoft" columns, the frame of the
  WCT wires file. `LaserDir` always has norm 0.1; we normalise it and
  **assume** it is in the same axes.
- The large run scans one rotary stage (`ANGLE RNN600` 93.5°→129.1°) with the
  vertical direction component fixed; the small run has 5 settings × 4 shots.
- The periscope is at LArSoft (−247.7, 583.8, 351.7) cm: over anode 2 (online
  APA2), 105 cm from the anode plane. **You confirmed it can fire into the bad
  APA.** These two runs happen to fire toward +z, away from it: 0% reach anode 0.

**Sim-to-sim treatment:** keep the real port and mirror the beams in z
(`laser.flip: [1, 1, -1]`). Every shot then crosses anode 2 and then anode 0,
with a median 2.7 m of track in the bad APA's volume. Anode 2 gives the null
test for free. Mirroring swaps the U and V angle coverage (angle from drift in
the (drift, pitch) plane: U 31–84°, V 54–87°, W 51–86°). The earlier "shift by
one APA" option remains (`laser.shift_mm`).

Full understanding of the CSVs isn't needed for sim-to-sim. For sim-to-real
we'll want:

1. runs that actually fire into anode 0 (from the `.url` folder);
2. the frame and sign convention of `LaserDir`, and whether the position is the
   beam's entry point into the argon.

## Sim-to-real: run selection, data request, realities

### What the laser files say (`laser_summary`, `laser_select`)

`scripts/laser_summary.py` summarises every CSV in `inputs/` (55 files, 3
empty) into `runs/laser/laser-summary.{csv,md,pdf}` (one PDF page per file).
For each file it reports:

- timing in UTC;
- which stages move, and the repeated shots per setting;
- port and direction (azimuth around its circular mean, dip);
- for the bad APA (anode 0) and the control (anode 2): the fraction of shots
  entering, median track length, drift distances covered, and distance from
  the port at entry;
- per plane, the angle from drift and the fraction of shots within 10° of the
  wires.

The TIMESTAMP column is the DAQ's 62.5 MHz clock since the epoch: decoded it
is UTC, one hour before the CET filename time. So **CSV rows match trigger
records one to one** by timestamp.

- Every non-empty file's beams cross anode 2. Only **five fire into the bad
  APA** (azimuth ≈ 180°, toward −z), all entering it 130–140 cm from the port,
  clear of the messy near-port region.
- No file has tracks within 10° of any plane's wires (closest ≈ 28° to U), so
  real laser data will not break the impact-bin degeneracy geometrically (see
  learner 2).

`scripts/laser_select.py` applies the criteria, ranks the runs and drafts the
request: UTC window ±1 min, every n-th shot to stay under 500 records,
volume at 137 MB/record (from a PDHD one-record file).

| role | file | UTC window | shots | take | GB | why |
|---|---|---|---|---|---|---|
| target | 2024-11-23_19.22.01 | 2024-11-23 18:23–18:25 | 311 | all | 42 | 311 identical, isochronous shots at 107 cm drift: averaging (~18× less noise), clean shapes |
| target | 2024-12-04_00.07.41 | 2024-12-03 23:08–23:11 | 509 | every 2nd | 34 | near-isochronous, short drift 39–91 cm (little diffusion) |
| target | 2024-12-04_00.41.40 | 2024-12-03 23:45–00:15 | 8582 | every 18th | 64 | azimuth scan ±20°: angles 41–90° (U), drift 62–303 cm; 45 min, a stability check |
| target | 2024-12-04_08.29.13 | 2024-12-04 07:34–07:40 | 2605 | every 6th | 58 | dip 16°, widest drift 16–333 cm |
| target | 2024-12-04_01.28.07 | 2024-12-04 00:31–00:36 | 2004 | every 5th | 54 | same family as 00.41.40, 45 min later (optional) |
| control | 2024-12-03_23.29.30 | 2024-12-03 22:29–22:31 | 129 | all | 17 | anode 2 only, 129 identical shots, 0.7 h before the Dec 3–4 targets |
| control | 2024-11-23_18.07.41 | 2024-11-23 17:10–17:13 | 166 | all | 22 | anode 2 only, 166 identical shots, 1.2 h before 19.22.01 |

**Staged plan.**

- **Tier 1** (~115 GB): 19.22.01 + its control 18.07.41; 00.07.41 + its control
  23.29.30. These are two target/control pairs 11 days apart: each target has a
  nominal-APA run on the same evening, and the pairs compare time.
- **Tier 2** (~120–175 GB): 00.41.40, 08.29.13, optionally 01.28.07.
- Plus, per run: a few random/pulser triggers for noise, and the channel
  status.

### Realities to handle

1. **W-plane charging.** Data may precede W's equilibrium, or capture it
   changing. Monitor, per shot, observables sensitive to V_W: on the bad APA,
   the net W charge per unit track length, W/V amplitude ratios, and the
   bipolar balance of W. Look for trends within long runs (00.41.40 spans
   45 min) and between Nov 23 and Dec 3–4. Fit stable periods separately, or
   with a time-dependent V_W. Need: the cathode/drift HV history and trip log
   for Nov–Dec 2024. A ramp or trip changes the field W charges in.
2. **Beam ≠ ideal line.** Near the periscope there are clear non-track regions
   (mirror/lens imperfections). Cuts:
   - drop depositions closer than L_min to the port (the bad APA's segments
     start ≥ 130 cm out, but the control anode's do not);
   - require a single, continuous track in the predicted corridor on the
     collection plane (V on the bad APA, W on nominal anodes);
   - reject halos and split beams by the transverse width of collection hits
     around the track;
   - reject shots whose charge profile along the track has gaps or blobs.
3. **Track position is measured, not assumed.** PDHD has large space-charge
   distortions (the laser exists partly to measure them), and the CSV
   direction conventions are unconfirmed. So the depositions fed to the
   forward model should come from each shot's *measured* track, not from the
   CSV line. The line from port and direction defines a search corridor; a
   straight-line fit on the collection plane, with the transverse position
   from the induction planes, gives the depositions. The offset between the
   two is itself a check of the CSV conventions and of space charge.
4. **Intensity and charge.** Laser ionization varies shot to shot and is not
   MIP-like: fit a dQ/dx per shot (or per track segment) as a nuisance
   parameter; mask ADC saturation (check the bad APA's V, which now collects
   on a baseline set for induction); include electron lifetime.
5. **Time origin.** Profile t0 per shot or run, as in the closed loop, then
   check it against the laser-trigger timing.
6. **Noise and noise filtering.** Fit on noise-filtered waveforms (WCT PDHD NF),
   but check that filtering does not distort the slow, small W signal; else fit
   raw with a noise model. Real noise enters χ² as a measured spectrum, not a
   white 3.5 ADC.
7. **Other activity.** Cosmics crossing the corridor: mask the overlap or
   drop the shot.
8. **Diffusion and drift speed.** Free or calibrated parameters; the drift
   range of the scans constrains them.

### First real file: run 32814 (2024-11-23 laser run)

`np04hd_raw_run032814_0000_dataflow6_datawriter_0_20241123T182422.hdf5`
(in `/nfs/data/1/bviren/data/pdhd/laser`), checked with
`scripts/daq_inspect.py`:

- **It is the laser run.** All 39 trigger records have timestamps equal to
  CSV shots (0-tick difference) and trigger type 0x04000000. Trigger number n
  = CSV row n − 1.
- **Records are spread round-robin over 8 dataflow writers:** this file holds
  every 8th record (triggers 6, 14, …, 310). All 311 shots need the first file
  of each writer, `run032814_0000_dataflow{0..7}`, about 34 GB.
- **The bad APA's track is where predicted:** an isochronous line at tick
  ≈ 2000 across U, V, W. V is unipolar and W bipolar. Anode 2 shows the beam
  near the periscope with large blob/ringing artifacts; anodes 1 and 3 show
  only cosmics.
- **Saturation.** The laser deposits ~100× MIP ionization (W ≈ +1500/−2400 ADC
  vs ±15 ADC simulated at 5000 e/mm). On the bad APA, ~500 V channels hit
  16383 (median peak at the rail) and ~270 U channels clip at both rails. W
  never saturates (raw 1082–13142). Fits must treat clipped samples as
  censored: mask them, plus a recovery window, since cold electronics ring
  after saturation. W, the most informative plane, is clean.
- **Baselines follow the new roles:** on the bad APA, V ≈ 790 ADC (the
  collection setting) and W ≈ 8230 (induction). WCT's PDHD default assigns
  plane baselines by index (U, V high; W low), the reverse of anode 0's V/W.
  The simulation must set anode 0's baselines per plane before comparing with
  real ADC. This is harmless for the noise-free analog fits so far.
- The simulated dQ/dx (5000 e/mm) must be raised toward the real laser's for
  realistic saturation studies; per-shot intensity is a fitted nuisance.

### Run 32814 analysed (all 311 shots)

Recipes: `real_extract` (decode the eight dataflow files; anodes 0 and 2,
ticks 1500–2700; 2 min, 1.9 GB), `real_shots`, `real_footprint`,
`real_sim` (WCT of the actual, unmirrored beam with each candidate FR) and
`real_compare`.

- **Shot to shot:** W intensity varies 41% rms. Saturated channels on the bad
  APA's V range from 0 to ~700 per shot (median 487); W none. Arrival time
  jitters by 19.7 ticks rms (~10 µs), confirmed independently on V. So
  `real_shots` aligns each shot (W cross-correlation, 0.1 tick), scales it to a
  common W intensity, and averages each sample over shots in which it is not
  saturated or recovering (weak shots fill in what strong shots clip). 302 of
  311 shots kept; the 9 rejects have big anode-2 charge (near-port blobs).
- **Geometry and mapping check out on anode 2:** the real footprint matches the
  simulated beam channel for channel (U ~480–650, W ~2080–2330).
- **The bad APA carries signal on every channel during a laser shot**
  (800/800/960 lit vs a footprint of 303/518/480). Outside the footprint the
  level steps at fixed channel boundaries, suggesting pickup per group of
  front-end channels. On W it is linear in the laser intensity (off/on ≈ 0.7
  for weak and strong shots alike); on U it grows with saturation (0.14 → 0.35).
  Anode 2 and anodes 1/3 don't show it. Hypotheses: coupling through the
  floating W plane's disconnected bias network, or something in the bad APA's
  electronics configuration.
- **Correction (single-shot views, `scripts/shot_view.py`):** the off-footprint
  signal is **caused by saturation**, not by the floating W.
  - In the weakest shots (e.g. trigger 211, nothing saturated) the bad APA is
    clean: signal only inside the simulated footprint.
  - In saturating shots, rectangular blocks of baseline shift appear on whole
    groups of channels from the track time onward, and channels sharing
    front-end groups with saturated V channels copy their shape. In run
    32933, W 1600–1900 shows a "track" mirroring the saturated V 800–1100.
  - The earlier "linear in intensity" result was wrong: that weak sample had
    only 4 shots.
  - Only 3 of 302 shots in run 32814 are saturation-free (11 with ≤ 100
    saturated channels), but each is a ~100× MIP signal, so even a few give a
    precise average.
  - Plan: (1) first comparison on unsaturated shots only; (2) for the rest,
    mask whole front-end groups (from the channel map's FEMB/ASIC columns)
    containing saturated channels over the affected ticks; (3) look for laser
    runs at lower intensity.
- **Not isochronous after all:** the track's arrival tick varies ~50 ticks
  (~25 µs, ~4 cm in drift) across the bad APA, with a cusp at one z (U ≈ 770,
  W ≈ 2380). This looks like space charge, so depositions must come from the
  measured track. W also shows a faint, slow band after its main signal,
  worth comparing with G-bad-T's stretched 0.5-pitch path.
- Run 32933 = the 2024-12-04_00.07.41 laser run (trigger 3 = shot #2), same
  8-writer layout; the track at ticks ~1000–1350; saturates similarly.
- **Consequence:** the first `real_compare` (raw shot average vs WCT, all
  candidates) gives 96–100% residual for every FR. That is meaningless until
  this component is removed or modelled. Next: the WCT PDHD noise filter
  (coherent-noise subtraction per channel group, with signal protection) on
  the extracted frames, checking it removes the off-footprint signal without
  distorting the on-track waveforms. Alternatively, fit a per-group common
  waveform as a nuisance.

### Saturation veto (`real_veto`, `scripts/sat_veto.py`)

A shot's score is its worst channel's excursion over its headroom to the rail
it moves toward (16383 − baseline upward, baseline downward); 1 = at a rail.
Good at cut f means: score < f, a track present (≥ 50 V channels > 100 ADC),
and the worst channel's peak away from the window edges.

| run | shots | at a rail | good f=0.9 | good f=0.5 | good f=0.3 |
|---|---|---|---|---|---|
| 32814 (2024-11-23_19.22.01) | 311 | 308 | 3 | 0 | 0 |
| 32933 (2024-12-04_00.07.41) | 509 | 352 | 152 | 130 | 92 |

- Run 32814 (the identical isochronous shots) is **invalidated** by a strict
  veto.
- Run 32933 keeps **130 good shots at f = 0.5** (126 if anode 2 must pass too).
  Its scores are bimodal (one cluster at 0.1–0.3, the rest at the rail), and
  good shots are spread evenly over the azimuth scan and time, i.e. random
  intensity fluctuation. Shot 450 (the lowest score) shows a clean track: U and
  V clear, W ±50–80 ADC.
- Implication for the remaining runs: expect ~25–30% usable shots per run if
  intensity behaves as in run 32933; the 8582-shot scan (00.41.40) should then
  yield a few thousand. Worth checking whether any run used attenuation.

### The shifters' run list (`others/pdhd-laser-runs.csv`)

Pasted from a web spreadsheet with a growing gap of empty cells between the
Goal column and the next block. `scripts/fix_laser_runs.py` repairs it
(anchoring on the Good?/CIB On-Off fields) into `inputs/pdhd-laser-runs.csv`
(136 runs, June–December 2024; positions logged only from 32719, 8 Nov).
`scripts/laser_runs_join.py` matches each laser CSV to its run by date and
trigger count, with ordered assignment for same-day, same-count groups:
`runs/laser/laser-runs-joined.csv`. 8 CSVs are unmatched (counts differ).

- **HV is not constant:** 0, 100, 141, 170, 176 (nominal), 200–259 kV. Run
  32814 was at **141 kV** (~400 V/cm), another reason to drop it. Drift speed
  and field are per-run quantities from the run list (`config.yaml:
  real.runs.<run>.hv_kv`), not free parameters. One note says the APA biases
  were not adjusted at 208 kV, so near-wire fields differ from nominal at
  non-nominal HV too.
- **Target runs:** 32933 = 00.07.41 (176 kV); 32934 = 00.41.40 (176 kV, attenuation
  −4500); 32935 = 01.28.07 (−5000); 32942 = 08.29.13 (−5000). The attenuated runs
  should saturate less.
- "Laser artefact test" runs (32769–32796) studied laser-related artifacts:
  no light into the TPC, no bias on online APA1/APA3, max attenuation. Worth a
  look against the group shifts we saw.
- LBLS mirror runs (P1 aimed at mirror module 1 on the downstream field-cage
  wall): 32866–32873 (259 kV) and 32931/32932 (176 kV). A reflected beam
  heading back toward −z could cross the bad APA at new angles.

### Measured beams (`real_trackfit`, `scripts/track_fit.py`)

Per good shot, a straight beam is fitted to the V collection peaks and the U
zero crossings. The prediction is where the line crosses each channel's wire
segment (from the wires file), converted to drift time. The loss is robust,
and U hits are associated through the mode of their residuals, so cosmic rays
cannot capture the fit.

Free parameters: direction, time origin, and the **port offset across the
beam** (along u × x̂). That offset is the only identifiable port coordinate:
moving along the beam is absorbed by T0. **U−V offset fixed at 2.1 ticks**
(`real.trackfit_duv`). That is the value the same fit returns on simulation
of the fitted beams (`sim_as_real.py`): 2.02 for G-bad, 2.15 for G-bad-T,
2.01 for P(float). It is the plane spacing at the local drift speed, about
1.1 µs.

- **History, a lesson.** The first fit pinned the port to the CSV value and
  let the U−V offset float. It returned 7.8 ± 2.7 ticks, varying from shot to
  shot, and I briefly read this as a plane timing effect. It was a misplaced
  beam absorbed as a time offset: simulating those beams gave U lags
  correlated with the track's slope across the U wires.
  - The user pointed out that U, V and W share amplifier and ADC chips, so a
    per-plane time shift has no mechanism. Compare a bipolar zero crossing
    with a unipolar peak, which gives a physical offset of about 1 µs.
  - Freeing the port (y, z) at first slid ports metres along the beam
    (degenerate), and 4 beams missed the anode. This was fixed by moving the
    port only across the beam.
- **Result.** The fit closes on simulation to 0.15 mrad. On data, 118 of 130
  shots give ≥ 10 U hits with a V residual < 5 ticks. The V residual median
  is 2.0 ticks. The fitted direction differs from the CSV by a **nearly
  constant 37 mrad (~2.1°)**, a systematic offset in the logged angles.
  Ports move a median 15 mm across the beam.

### Waveform comparison (`real_timing`, `real_shape`, `real_pershot`)

The candidates are simulated on the fitted beams on anode 0. A control
simulates G-nom on the same beams continued into anode 2. The control
inherits the extrapolation, and the veto does not cover anode 2.

- **One amplitude per shot (`real_pershot`) does not work.** The laser's
  ionization varies by tens of percent along the track, channel to channel.
  U and V leave 35–55% of the signal.
- **Hit timing (`real_timing`).** Data minus simulation per channel, using the
  collection peak and the induction zero crossing, with one common shift per
  shot. On the bad APA, U and V agree with all bad candidates to ≤ 0.3 tick,
  with a per-shot scatter of about 0.5 tick.

  | candidate | W−V (ticks) |
  |---|---|
  | G-bad-T | −1.0 |
  | P(float) | −2.2 |
  | P_b(float) | −2.2 |
  | P0 | −15.0 |
  | G-bad | −19.2 |
  | G-nom | −18.6 |

  **The real W floats.** On the control, G-nom leaves U−V +4.1 and W−V +0.8
  ticks.
- **Shape (`real_shape`).** Per-plane lag, per-channel lag (±3 ticks) and
  free amplitude; residual fraction against the noise floor.
  - U and V leave about 20% and 10–12% on the bad APA, with all bad
    candidates alike. The control leaves 7–21% against G-nom. Together these
    set the method's systematic level: electronics shape, diffusion, and
    near-saturation tails on anode 2.
  - W (floor about 34%): G-bad-T 49%, G-nom 61%, P0 67%, G-bad 68%,
    P(float) 72%, P_b(float) 82%.
  - With amplitudes predicted from the V ionization profile against hit tick:
    G-bad-T 54%, with the data at 1.15× its W amplitude. P(float) 89%, with
    the data at 0.56× its W amplitude (its W is about 2× too big). P_b(float)
    is at 0.38×.
- **After LMN resampling and coherent-noise subtraction (2026-10-06).** The
  W noise floor falls from 34% to 21%. W residuals: G-bad-T 47%, G-bad 68%,
  P0 66%, P(float) 72%, P_b(float) 83%. W−V timing: G-bad-T −0.2, P(float)
  and P_b(float) −1.5, G-bad −19.3, P0 −14.6 ticks (500 ns). The ranking is
  unchanged.
- **What the images show** (`real_images`) drives the bad fits:
  - the beam's entry at the APA edge: V edge-channel flag, W negative blob,
    not simulated;
  - cosmic rays in the corridor;
  - bends in the drift-time profile (shot 477);
  - a broad track that mimics the beam in the V view (shot 194): it is on
    other U channels, so it is not parallel in 3D; steep along drift, so most
    likely a cosmic ray, not a reflection. It fails the beam-fit cut;
  - noisy channels.

  Next: mask the edge region and other tracks, add a smooth time correction
  along the beam, and veto shots with extra tracks.
- **Conclusion.** G-bad-T best describes real W (it was tuned to data). Our
  physical floating model has W's timing right but its amplitude about 2×
  too large. The target for real learning is L2[data] starting from P(float).
  Candidate physics for the deficit: the equilibrium potential, partial
  collection on W, and the mesh.

### Raw-data conditioning (`scripts/rawdata.py`)

- **Sampling.** PDHD ADCs sample every 512 ns; the simulation is at 500 ns.
  Production first resamples the raw data to 500 ns by the LMN method. The
  analyses now do the same (`lmn_resample`): pad to a rational size (125 raw
  ticks = 128 ticks at 500 ns = 64 µs) with a linear ramp, zero-pad the
  spectrum, and transform back with interpolation normalisation.
  - It agrees with wire-cell-python's `lmn.interpolate` to 1e-13.
  - Before this, the simulation was linearly interpolated onto the 512 ns
    grid. That handled the time scale but smoothed the simulated waveforms
    slightly. Ignoring the 512 vs 500 difference altogether would look like a
    time-dependent shift: 2.4% of elapsed time, which is 12 ns per tick.
  - All ticks of `track_fit` and the comparisons are now 500 ns.
- **Coherent noise.** The groups are taken from the WCT PDHD noise filter
  (dunereco `pdhd/chndb-base.jsonnet`): 40-channel U and V groups shifted by
  +3 channels on anodes 0 and 2, and 48-channel W groups. Each group's
  per-tick median is subtracted, with samples beyond 5σ (dilated ±10 ticks)
  protected. The step runs after the resampling, as in production.
  - Shot 146: noise U 11.1→7.9, V 11.7→8.1, W 8.6→6.4 ADC, with the same on
    anode 2.
  - W's block-structured noise disappears, revealing the W track's
    structure: leading positive, trailing negative, and a broad diffuse
    negative band behind.
- **Images** (`shot_images.py`): full-resolution channel × tick images of
  data and aligned, amplitude-scaled simulation for chosen shots.

### Track masking (`real_mask`, `scripts/track_mask.py`)

Each shot is profiled along its fitted beam. Each channel's wire crossing
gives s (mm down the beam) and its expected tick; only the beam fit is used,
no FR. In a corridor (U, V ±25 ticks; W ±40), samples above 3σ give the
amplitude, the centroid offset, and the transverse RMS (the time spread
about the centroid). Flags:
- **overlap**: RMS above median + 5 robust spreads, or amplitude outside
  0.3–2.5 × its running median;
- **bend**: on the collection plane, the offset minus a robust straight line
  in s, smoothed, beyond 4 ticks, or a slope beyond 2 ticks per 100 mm;
- **end**: 150 mm at each end.

Flags become s intervals (±25 mm), masked on all planes. On the bad APA only
U and V flag (its W is weak, and it is the plane under study).
- **Result:** the bad APA masks a median 29% of the track (53% at the 90th
  percentile), the control 42%.
- **Effect:** U and V shape residuals on the bad APA fall from 20%/10% to
  1–3%. G-nom on the control fits to near noise: U 3% (floor 0.6%), V 3%
  (2.5%), W 0.6% (0.5%).
- **W on the bad APA** (masked): G-bad-T 38% against a floor of 27%;
  P(float) 69% (its amplitude 2× too large); G-bad 65%.
- **Timing (masked):** W−V is +0.0 for G-bad-T, −1.25 for P(float), −20.0
  for G-bad, −14.5 for P0.
- **Displays:** `shot_images.py --mask` marks the expected track (green
  channel and tick bars beside the axes, a dashed corridor) and the masked
  stretches by cause, with the RMS, centroid and amplitude profiles against
  s below the images.

### Bends (`real_bend_map`, `scripts/bend_map.py`)

The drift-time offset from a straight line, mapped in 3D, is localized at a
fixed drift coordinate: x ≈ −2894 mm, about 620 mm from the anode plane,
with a spread of 53 mm against 94 mm for the tracks' starts. The two
azimuth-scan groups, whose x ranges differ by 130 mm, show it at the same x.
- Its size depends on the beam's path (correlation with direction about
  0.55). There is no time trend within the first scan group; over the run,
  time and direction are confounded.
- U, V and W agree through different channels, which excludes electronics
  or channel mapping.
- Candidates: a field-cage divider defect (localized at one x; these beams
  run 0.5–2.5 m below the top field cage), localized space charge from flow,
  laser-made ion columns (disfavoured: fixed x, no clear growth), and
  temperature or purity gradients (smoother).
- **Discriminator:** cathode HV. A space-charge distortion relative to the
  field scales roughly as 1/E²; a divider defect's fractional error does not
  change with the voltage.
- Note appendix A outlines a SIREN space-charge or defect fit (S0 uniform,
  S1 flow, S2 low-order basis, B boundary defects).

### Correction fits on real data (`real_l2_*`, learner 2)

- **Bases:** lrbad is the bad APA, from the firep floating-W solve
  (vwfloatm4.71b, as P_b(float)); lrnom is the control on anode 2, from
  **P-nom** = firep vw820m4.71b (W +820 V), which agrees with G-nom to
  0.8–3% of peak per plane. Each of 50 components is simulated through WCT
  on the fitted beams (100 WCT runs, about 10 min at -c16).
- **Data** (`real_l2_data.py`):
  - aligned to the prior's simulation (±80 ticks: the laser's jitter reaches
    about 70 ticks; ±30 failed on 16/118 shots) and moved onto its time base;
  - the ionization profile g(s) from the collection plane is divided out,
    and channels with g < 0.3 × median are masked (a near-zero g blew up 3
    shots to 95–99% of χ²);
  - masks applied, and shots losing > 50% of their channels or with an
    alignment amplitude < 0.2 skipped;
  - stored cropped at 9 shifts.

  Result: 104 of 118 shots on the bad APA, 89 on the control. Even shots
  fit, odd shots held out.
- **Degeneracy:** unregularised NNLS collapses onto 1–2 components with
  the same residual, because laser tracks sample all impacts alike. The fit
  uses χ² + λ s|w − w_prior|², with λ the largest whose held-out χ² is
  within 1% of the best: 0.01 on the bad APA, 0.03 on the control.
- **Bad APA results:**
  - held-out W residual falls from 111% to 75% (U and V unchanged);
  - shape scoring: L2 W 42% (G-bad-T 37%, P_b(float) 82%; floor 26%);
  - W amplitude: data are 0.87× its prediction (prior 0.33×);
  - V 1.2%, the best candidate; W−V −0.3 tick;
  - bin weights 1.01, 1.21, 1.19, 0.40, 0.72, 0.40: charge is removed near
    half pitch, close to W, much as the Garfield tuning renormalised the
    0.4 and 0.5 paths.
- **Control:** P-nom, G-nom and L2-nom are all at noise in the shape
  scoring, so there is no significant deviation from the nominal model. In
  the fit windows L2-nom trades U (76→57%) against V (35→44%) by emptying
  bins 0.4 and 0.5, which is unphysical.
- **Lessons:** only the track-averaged response is identified. The fit
  windows are dominated by per-channel timing jitter on the induction
  planes (U 56–76% without nuisances, 3% with them). Next: per-channel or
  along-track time nuisances in learner 2, and data that sample impacts
  differently (other angles, other periscope, cosmic rays).

### Along-track time nuisances (`learner2_tn.py`, `real_l2_fit_tn`)

- **Model:** y_c(t + τ(s_c)) = Σ w_k S_kc(t), with one smooth τ(s) per shot.
  τ is estimated on the collection plane by per-channel correlation with the
  current model, then smoothed by a running median over ±7 channels in s.
  It is applied to every plane at each channel's s, so plane-to-plane timing
  stays with the FR.
- **Fit:** alternates τ and NNLS (4 iterations); the Gram matrices do not
  depend on τ. Every scored composition, including the prior and held-out
  evaluations, gets its own τ.
- **Noise floor:** estimated from each window's first 40 ticks, which
  precede the signal. The windows' floors are high: the bad APA's W 49–55%,
  V 6–8%.
- **Data:** `real_l2_data.py` also stores padded windows (±8 ticks) and each
  channel's s.
- **Bad APA (λ = 0.03):**
  - τ_rms 1.33 ticks;
  - U 21→10% (floor 3%), V about 18–20% (floor 6–8%), held-out W 105→69%
    (floor 49%);
  - weights 1.13, 1.31, 1.08, 0.66, 0.67, 0.40, much as without τ, so the W
    correction is robust;
  - re-simulated L2T scores W 41.9% in the shape comparison, W−V −0.14 tick.
  - V's excess is not timing (unsmoothed τ gives the same) and not amplitude
    (per-channel amplitudes take it only to 18%): it is a remaining
    collection-shape difference over long windows.
- **Control:** U gets worse with τ from W (about 100%). In the data, U lags W
  by about 3.5 ticks relative to P-nom and G-nom, correlated with the
  track's slope (−0.5), which means the beams extrapolated into anode 2 are
  misplaced. λ = 1 holds the composition at the prior (weights 0.76–0.97).
  **Next: fit the beams on anode 2 itself** (track_fit with W collection
  peaks and U/V zero crossings) before the control can test corrections.

### Anode 2 on its own (the control; `*_a2` rules)

- **Shots:** veto with anode 2 as the target (`real_veto_a2`): 463 of 509
  shots are good there, against 130 on the bad APA and 127 on both.
- **Beam fit:** `track_fit.py --anode 2 --collection W --induction U,V
  --offsets U=3.7,V=2.4 --free-port`. The offsets are calibrated on G-nom
  and P-nom simulation from the true beams (U 3.92/3.44, V 2.50/2.25).
  With the port pinned at the CSV position, the free offset gives U−W
  +15.6, the placement artefact again. Of 462 fitted, 436 are kept (n_V ≥ 10,
  rms < 5); W rms 0.7 ticks, U and V spreads 0.7 and 0.5.
- **Generalised tools:** `track_fit.py` now takes any collection plane and
  several induction planes, each with its own offset (it reproduces anode 0
  exactly). `track_mask.py --offsets` takes per-anode offsets.
- **Timing with its own beams:** U−V −0.23 and W−V −0.54 against G-nom; +0.02
  and −0.76 against P-nom. The earlier +4-tick U lag was beam misplacement.
- **Shape:** U 1.0–1.2% (floor 0.3), V 2.0% (1.4), W 0.4% (0.3). The data's
  U and V are 3–10% larger relative to W than both models predict, which
  could be gain or FR; a gain calibration is needed to tell.
- **Learner 2 control** (311 shots):
  - with τ: λ = 0 (the 1% rule allows no pull toward the prior); held-out U
    17→13%, V 24→19%, W 3.0→2.6%;
  - but the composition collapses onto two components, and the
    shape-scoring gain is nil;
  - so it is a track-averaged adjustment (likely the induction amplitude),
    not an identified correction, and there is no evidence of a deviation
    from the nominal models.
- **Removed:** the old extrapolated-beam control rules
  (`real_depos_fit_ctrl`, `real_sim_fit_ctrl`).

### Electronics response vs field response (`real_er`, `real_gain`, `real_continuity`)

There is no per-channel pulser calibration; the simulation uses a nominal
14 mV/fC and 2.2 µs everywhere. Three data-driven separations:

1. **Shaping time per plane** (`real_er.py`): the simulation is re-shaped by
   the ratio of cold-electronics spectra, ER(τ)/ER(2.2), regularised, and
   scored with per-channel nuisances.
   - Best τ: control W 2.03–2.13, U 2.29–2.34, V 2.02–2.14 µs; bad APA
     V 2.17 (L2T), U 2.08–2.18 µs.
   - Residual changes are < 0.15% over 2.0–2.4 µs, so the scan is shallow
     (±0.15 µs). There is no common shift, so the plane shape differences
     are not electronics.
2. **Per-channel gain** (`real_gain.py`): amplitude per channel relative to
   the collection-plane profile, over all shots.
   - The collection channels' spread is 2.2% (repeatable 0.98), which
     bounds the gain spread.
   - Induction plane factors vs P-nom are U 1.011 and V 1.040 (vs G-nom 1.05
     and 1.08). They are model dependent, hence FR.
   - Induction channel scatter (5–9%) repeats from shot to shot: sub-pitch
     impact dependence sampled by the repeated scan paths (or wire
     positions), not gain.
   - The front-end-group test (64-channel groups mixing U/V/W) is
     inconclusive: the laser covers too few groups.
3. **Charge continuity across the APA boundary** (`real_continuity.py`):
   signed collection integrals (sum rule) on anode 2's W and the bad APA's V,
   extrapolated in z to the gap (z_b = 2312, from 150–600 mm).
   - **f_V = 0.875 ± 0.004**, independent of the normalising model (four
     agree to 0.006). It assumes equal collection-plane gains (same settings).
   - Models: P_b(float) 0.788, L2T 0.795, G-bad-T 0.694, G-bad 0.698. All
     send too much charge past V (to W or the mesh).
   - This is consistent with W being 2× weaker in the data than in P(float).
   - It is the absolute constraint the learner lacked (it was normalised to
     the prior's V). **Next: add f_V as a constraint** (a sum-rule prior) in
     the correction fit, e.g. Σ_k w_k f_k = f_V.

### Laser run conditions and quality categories (pending, from David Rivera)

Some runs had **intentionally changing laser conditions**: attenuation,
energy, and possibly the periscope or mirror scans noted in the run list.
These should become a-priori inputs to the fit (per-shot intensity class,
expected saturation, etc.) instead of nuisances found after the fact.
David will also supply a **gold/silver/... run categorisation**. Because
few runs hit the bad APA, we may have to accept silver runs there. Anode 2
(the control) sees more shots, so it can use a stricter category.

### Learning on the control APA too

Plan: fit a correction to the nominal model, L2[data] from G-nom, on the
healthy anode 2's real data, in parallel with the bad-APA fit (from
P(float)).
- It is a control on the method: a correction of G-nom that is consistent
  with zero, or a small and physical one.
- It may show real deviations of a nominal APA from G-nom.
- Anode 2 has more laser shots, so its response may be recovered more
  precisely.
- Anode 2 needs its own saturation veto and its own beam fit (on W
  collection and V/U zero crossings), instead of beams extrapolated from
  anode 0.

### Pipeline (to build)

raw HDF5 (CIB trigger records) → match records to CSV rows by timestamp →
frames (`.npz`, xerosere's DAQ readers already produce WCT frame files) →
noise filter → track finding and selection in the corridor → measured
depositions → learner 2 with WCT as the forward model (real `ADC[data]`), with
t0, dQ/dx and diffusion as nuisances → `L2[data]` → held-out prediction on
other shots and runs, and comparison with G-bad and G-bad-T. Warm up on the
control anode first: learn the nominal APA's FR from its data and compare with
G-nom.

**Things to provide.**

- The raw HDF5 files (CIB trigger records) covering the Tier-1 windows, then
  Tier 2. Run numbers for those times, and whether the laser runs record
  every shot.
- Cathode/drift HV history and trip log for Nov–Dec 2024; anything known
  about when W began floating and how fast it charges.
- PDHD channel-status masks for those runs.
- Confirmation of the CSV frame conventions (still assumed: LArSoft axes,
  position = beam entry).

## Evaluation of `~/dune/xerosere`

**Sufficient for simulation; no C++ needed so far.** The sandbox mounts it
writable.

- Branch `wctfrdata` (from `master` 79c4043d) is checked out at
  `worktrees/wctfrdata/wire-cell-toolkit`, and variant `wctfrdata` is
  registered in `.xerosere/config.toml` but not built. Until C++ changes are
  needed, `env.sh` runs the `gcc15-wctmaster` install (the same commit) with
  `WIRECELL_PATH` taking `cfg/` from the `wctfrdata` worktree.

- `installs/envs/gcc15/bin/wire-cell` runs with `env.sh`'s library paths.
  Variants: `gcc15` (WCT `devel/` at `084d087e`, edep/spng feature branch),
  `gcc15-wctmaster`, `gcc15-wctspng`.
- WCT's `cfg/pgrapher/experiment/pdhd/` already assigns one response per anode
  (`params.files.fields` = [bestfit, 1d565, 1d565, 1d565]). Its `sim.jsonnet`
  uses `tools.pirs[n]` per anode, so `cfg/sim-laser.jsonnet` only overrides
  `fields`.
- `DepoFileSource` reads our depo `.npz` ((N,7) float, (N,4) int, checked
  against its source). `FrameFileSink` writes frames.

**Gaps.**

1. The `wirecell-*` commands on `PATH` come from `~/newsp/python`, not
   `~/dune/xerosere/python/wire-cell-python`, and neither is importable from
   firep's `.venv`. Plan: install xerosere's copy editable into firep's `.venv`.
2. Done: the `wctfrdata` branch, and `scripts/firep_to_wct.py` (firep → WCT
   response file, 21 wires × 6 impacts).
3. GPU: use the cu124 side environment for firep training (S4, S6).

## Things to provide

- [ ] **From X. Ning**: the untuned Garfield V_W=0 response in WCT format (and
      V_W=−100 if handy); the tuned parameters (f₅, f₆, start points, stretch
      factors, with MCMC widths), including what the label
      `0.01_2.10_1.00_1.90_550` means; the mesh position in her Garfield cell; and
      how the per-path stretch is defined (slide 14). With these we can also
      rebuild the truth from the untuned file ourselves, which checks our
      understanding.
- [ ] The 8 data tracks' directions (from imaging) and her data waveforms, if
      shareable: a ready-made sim-to-real benchmark for later.
- [ ] Laser runs that fire into anode 0 (not blocking).
- [ ] Choices: which wire-cell-python checkout; electronics settings
      (defaults: 14 mV/fC, 2.2 µs, PDHD params).

## Plan

**S0 — environment** (`check_env`). wire-cell-python importable from the demo
python; `wctfrdata` variant if wanted.

**S1 — the target** (`fr_good_bad` → note Sec. 3). Done. Next: once the untuned
file arrives, `fr_compare` untuned vs tuned (the correction to learn), on the
scoring side.

**S2 — laser** (`laser_coverage` → Sec. 4; `anode_box`, `laser_depos`). Done
for sim-to-sim. Next: coverage of impact position within the pitch per plane.

**S3 — WCT simulation** (`data`, `sim_prior`, `frames_data`). Done for the
noise-free, fluctuation-free case. Next: a pre-digitizer (float) frame output
for the S5 closure, and a per-shot "how different is data from the prior"
metric.

**S4 — firep bad-APA models** (`firep_*`, `prior`). Done: the landing map, the
floating equilibrium, and priors at V_W = 0, −100 V and floating. Waiting on
Ning's untuned file for B0. Next: finer impact sampling (11 or 21 impacts) to
see how much the 6-path tabulation misrepresents the 0.4–0.5-pitch region.

**S5 — differentiable forward model** (`forward_closure` → Sec. 5). A torch copy
of the WCT chain: diffusion onto WCT's impact grid, convolution with field and
electronics response, resampling, gain, soft digitisation. Validate against WCT
until the residual is far below the prior–truth difference.

**S6 — fit** (`fit`). B1 done by WCT-in-the-loop scans. B2 with learner 1
fails on W for a reason we understand (see Findings; decision needed). Learner
1 → 2 → 3 above. Electronics, t0,
drift speed, diffusion and dQ/dx fixed at true values. Output a WCT response
file.

**S7 — score** (`score` → Sec. 6). Learned vs truth per plane and impact.
Fraction of the prior–truth difference recovered. Sum rules. WCT re-simulation
vs data. Null test on anode 2. For learner 1: fitted V_W and mesh position vs
the floating-equilibrium prediction.

**S8 — robustness.** Noise and laser repeats. Free t0, gain and diffusion.
Pointing error. Fewer shots or fewer angles (Ning used 8 tracks: how few
suffice?). Optionally the good→bad stress test.
