# Unified adaptive MPT platform — architecture

Status words used in every document of this platform:

| Word | Meaning |
|---|---|
| implemented | code exists and is reachable |
| tested | covered by automated tests that can fail |
| simulated | exercised end to end on synthetic raw data with a separate forward model |
| hardware-unverified | never run against a board, coil, camera or specimen |

Everything below is implemented, tested and simulated. Everything below is also
hardware-unverified.

## Data flow

```
Excitation design        stepped sine | pulse | multisine | chirp
      |                  prism.stepped_sine / pulse / multisine / chirp
      v
Instrument contract      prism.waveform_contracts (mock and replay only)
      |                  measured coil current + RX, synchronous, hashed waveform
      v
Pose association         prism.spatial_adapter (Spatial-Tracking-MCP records)
      |
      v
Signal engine            per-period phasors, deconvolution, or gated transients
      |                  background, saturation, coherence, distortion, noise
      v
Tensor inversion         prism.fd_inversion (per frequency) / prism.td_mpt (per gate)
      |                  prism.physics_validator.quality gates rank and condition
      v
Relaxation model         prism.dsrf (DSRF, PSD tensor terms, skin-effect prior, bootstrap)
      |                  prism.pulse (finite pulse, measured current)
      v
MPTResult                prism.unified (one type for FD, TD, MS, CH, FEM, REF)
      |
      +--> compare / match_references     prism.unified, prism.reference_library
      +--> sufficiency gate               prism.sufficiency
      +--> next waveform and pose         prism.waveform_model, prism.waveform_optimizer
      +--> dashboard                      prism.unified_session, prism.unified_page
```

## Module map

| Phase | Modules | Reuses |
|---|---|---|
| P1 | `conventions`, `analytic`, `dsrf`, `fem_reference` | `solver_benchmark`, `reference_bank` conventions |
| P2 | `pulse`, `coil_circuit` | `dsrf` |
| P3 | `coil_models`, `simulate`, `td_signal`, `td_mpt` | `mpt.design_matrix`, `pose_join` |
| P4 | `stepped_sine`, `multisine`, `fd_inversion` | `signal.phasor`, `physics_validator.quality` |
| P5 | `chirp` | `fd_inversion` |
| P6 | `waveform_model`, `waveform_optimizer` | `multisine`, `chirp`, `pulse` |
| P7 | `unified` | all engines |
| P8 | `unified_benchmark` | all engines |
| P9 | `sufficiency`, `unified_session`, `unified_page`, `scan_dashboard` | `physics_validator` |
| P10 | `waveform_contracts`, `mock_waveform_server`, `spatial_adapter`, `unified_integration`, `reference_library` | `experiment.read_tool_result`, `hardware_session.StopController`, `continuous_fusion` |

## Design decisions

**Current, not voltage.** Every transfer impedance is normalised by the measured current
channel. The pulse correction can take its current from the record (`current="measured"`).
A commanded pulse or drive voltage is never used as if it were coil current.

**TD data do not contain the instantaneous term.** `c0*delta(t)` vanishes for t > 0, so a
pulse result has no absolute spectrum until the caller supplies a DC limit (0 for a
nonmagnetic object). The code raises rather than assuming it.

**Slow relaxations.** A relaxation slower than the last gate is almost invisible in the decay
and still shifts the real spectrum by its whole amplitude. Pulse data often fit equally well
with and without such terms. The absolute spectrum of a pulse measurement therefore exists
only if (a) the late slope of the gates times time reaches 2, and a wide fit gives slow terms
at most a 25 percent share, or (b) the operator states a slowest rate from prior knowledge
(`slowest_rate_rad_s`). Otherwise `to_fd` raises. The assumption is written into the result,
and `slow_shift_bound` gives a profile-likelihood bound on what a hidden slower term could do.
The imaginary part needs none of this (`imaginary_from_decay`). In the frequency direction the
relaxation grid reaches 2.5 decades below the sweep, so a known DC limit is not forced onto
in-band terms.

**Stated uncertainty.** It contains receiver noise, undithered rounding, time-zero resolution,
position covariance when the position is estimated, and a Birge factor when the fit residual
exceeds the noise. It does not contain coil-model, pose, calibration or dipole-model error.
Those are systematic, do not show up in repeats, and dominate in the benchmark.

**Tensor route and eigenvalue route.** The tensor fit keeps each relaxation term positive
semidefinite and makes no common-eigenvector assumption. The eigenvalue route of the paper
is used only when `eigen_report` supports it. Three of the six real MPT-Calculator sweeps
tested support it (sphere, dual bar, thin disc); three do not (two keys and a stepped
tetrahedron, worst-row leakage 2.2 to 3.7 percent).

**Regularisation.** When sigma is known, fast relaxations get a Gaussian prior that falls as
zeta^(-1/2), the high-frequency behaviour of conducting bodies, scaled from the in-band
amplitude. It is a physical assumption and is recorded in the result.

**Forward model versus inverse model.** The simulator uses closed-form (coth) or
PCHIP-interpolated FEM spectra, a multi-turn winding section, a loaded voltage-driven circuit
for the FD family, receiver poles, quantisation and noise. The inverse uses DSRF, filament
coils, and the recorded current. Shared on purpose in the baseline: the dipole model, exact
receive calibration and RX pole, exact poses and position. The scenarios perturb those one by
one, and `matched_model` is the inverse-crime control.

**Labels.** `FEM-MPT` requires solver file hashes. Closed-form and synthetic references are
`REF-MPT` and always carry `synthetic: true`. A scan is synthetic unless every record says
otherwise; mixed scans are refused. File labels are checked for consistency in both directions.
They are not signed, so this is not authentication.

**Fail closed.** Rank-deficient or ill-conditioned geometry, missing calibration, uncovered
bands, unmatched backgrounds and altered waveforms raise. Nothing is filled in.

## What this platform does not do

- It does not drive hardware. `LIVE_CONTINUOUS_RELEASED` and `LIVE_WAVEFORM_RELEASED` are
  `False`, and the live waveform adapter does not exist.
- It does not run FEM. It reads sweeps produced elsewhere.
- It does not certify calibration, coil models, mesh convergence or material identity.
- It cannot see in-band odd-order distortion in a chirp, odd-order distortion in a pulse, or
  third-order products that land on excited multisine tones. `untested` lists say so.
- It contains no trained machine-learning model. The Gaussian process in the optimiser is
  fitted online to the physics model. The classifier in the benchmark is a test instrument.

## Reproducing the evidence

```sh
python -m pip install -e '.[test,classification,instrument]'
PRISM_MPT_CALCULATOR=/path/to/MPT-Calculator python -m pytest -q
python -m prism.unified_benchmark --output-dir captures/benchmark --mpt-calculator /path/to/MPT-Calculator
python -m prism.unified_integration --output-dir captures/mcp --spatial-python /path/to/spatial/python
```

The committed report in `docs/benchmarks/` is the full run. CI runs the quick version with the
same gates. Optimiser curves are left out of the committed JSON to keep it small.
