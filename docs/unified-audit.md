# P0 — Repository audit and regression baseline (2026-11-30)

Scope: PRISM at `e106ddd`, RedPitayaCore-MCP at `7bb028d`, Spatial-Tracking-MCP at
`d8e4657`, MPT-Calculator at `ddb99c2`. No hardware was contacted for this audit.

## Baseline evidence

| Check | Result |
|---|---|
| PRISM test suite, Python 3.11, clean venv | 49 passed |
| PRISM `Offline baseline` workflow on `main` | success, run 46095518701 |
| PRISM `Three-repository mock integration` on `main` | success, run 46095518744 |
| Golden numerical values | `tests/test_regression_baseline.py` |

`docs/software-handoff.md` and the README say the full CI suite and the real stdio MCP
transport were "not yet verified". That was correct when written. The two runs above
cover both, on the mock path only.

## Modules that are reused, not rewritten

| Need | Existing module | Decision |
|---|---|---|
| Phasor fit, current normalisation | `prism.signal` | Used as-is by the stepped-sine engine |
| Tensor design matrix `(xx,yy,zz,xy,xz,yz)` | `prism.mpt.design_matrix` | Single source of truth for all engines |
| Weighted inversion, rank and condition gates | `prism.physics_validator.quality` | Called once per frequency or gate group |
| Next-pose ranking | `prism.physics_validator.recommend_pose` | Extended with batch information gain, not replaced |
| Filament loop field | `prism.coil_field` | Kept as the inverse model. A second, independent elliptic-integral multi-turn model is added for validation |
| Analytic sphere | `prism.solver_benchmark.sphere_tensor` | Kept. Pole form and permeable sphere are added beside it |
| FEM CSV import, sweep provenance | `prism.reference_bank`, `prism.fem_runner` | Kept for exact-row import. A whole-sweep reader is added for DSRF |
| Scan sufficiency gate | `prism.scan_monitor` | Unchanged for the existing scan view. The unified view uses `prism.sufficiency`, which applies the same kind of limits to any axis and adds coverage and signal criteria |
| Pose association, motion bounds | `prism.pose_join`, `prism.continuous_fusion`, `prism.live_timing` | Reused through adapters |
| Stop latch, release gate | `prism.hardware_session` | `LIVE_CONTINUOUS_RELEASED` stays `False` |
| Instrument I/O | RedPitayaCore-MCP | No SCPI or socket code is added to PRISM |
| Camera and markers | Spatial-Tracking-MCP | No camera code is added to PRISM |

## Conventions fixed by the audit

- Time dependence `exp(+jwt)`. Induced RX voltage per TX ampere is
  `-j w mu0 h_rx^T M h_tx` (`prism.spatial_mpt`).
- Tensor unit m^3, dipole convention `m = M H`.
- MPT-Calculator writes angular frequency (rad/s) and `exp(-jwt)`: the imaginary parts of
  the native tensors are positive. Import therefore conjugates. `tests/test_fem_reference.py`
  checks this against an analytic sphere instead of assuming it.
- MPT-Calculator is GPL-3.0. PRISM reads its output files from a separate checkout and
  copies neither its code nor its data.

## Gaps found

1. No time-domain path: no pulse model, gating, or TD inversion.
2. No multi-tone or swept excitation. `prism.acquisition` accepts one integer frequency per file.
3. RedPitayaCore-MCP instrument mode supports a sine burst only, 4096 samples, 0.1 V peak ceiling.
4. FEM reference import needs exact frequency rows, so it cannot be used for DSRF or FD-to-TD.
5. Forward and inverse models in the existing end-to-end mocks are the same model. Those
   tests check software plumbing. They are not evidence of accuracy.
6. Spatial-Tracking-MCP returns `covariance_6x6: null`. Pose uncertainty has to be supplied
   by an independent calibration and must not be invented.
7. PRISM ships no licence file. This is left for the owner to decide.

## Literature supplied for this work

Papers were read locally under the reader's own licence. None is stored in this repository.

| Paper | Used for |
|---|---|
| Simic, Ambrus, Bilas (2023), DOI 10.1109/TIM.2023.3293556 | DSRF, FD-to-TD, finite pulse width, NLS inversion, NRMSE metric |
| Ambrus, Simic, Vasic, Bilas (2021), IEEE TIM vol. 70, 9505613 | Multi-turn elliptic-integral coil model, typical tracking error scale |
| Desjardins, Krause, Clapham (2015), DOI 10.1016/j.ndteint.2015.04.008 | Voltage-driven coil circuit with target feedback: commanded voltage is not coil current |
| Sophian, Tian, Fan (2017), DOI 10.1007/s10033-017-0122-4 | Pulse width versus spectrum, lift-off caveat, background choices |
| Kim et al. (2025), DOI 10.46670/JSST.2025.34.4.251 | Triaxial induction receiver, equivalent magnetic noise density as a noise specification |
| Pal, Kant (2020), DOI 10.1016/j.comnet.2020.107548 | Near-field validity range, loop coupling. Background only |

