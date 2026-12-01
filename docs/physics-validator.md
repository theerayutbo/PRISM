# PRISM Physics Validator — AI-Assisted Adaptive MPT Measurement (AI-AMPT)

## Purpose
Use independent forward FEM references as a plausibility check, not a ground truth oracle for unknown scrap. Distinguish inversion observability, measurement consistency, and simulation agreement. Never overwrite unconstrained measured tensors with a best-fit simulation or claim a percentage probability of correctness without independent calibration.

## Literature and upstream
- Wilson et al., [Efficient computation of the magnetic polarizability tensor spectral signature using proper orthogonal decomposition](https://doi.org/10.1002/nme.6606): NGSolve full-order snapshots and POD reduced-order frequency sweeps; reduced-order error estimates are not experimental uncertainty.
- [Computations and measurements of the magnetic polarizability tensor characterisation of highly conducting and magnetic objects](https://research.manchester.ac.uk/en/publications/computations-and-measurements-of-the-magnetic-polarizability-tens/): comparison with experiments and uncertainty in geometry/material parameters; thin skin depths challenge meshing.
- [Reduced order model approaches for predicting the magnetic polarizability tensor for multiple parameters of interest](https://doi.org/10.1007/s00366-023-01868-x): parameterized models for future conductivity/thickness uncertainty exploration.
- Upstream: https://github.com/MPT-Calculator/MPT-Calculator ; historical https://github.com/BAWilson94/MPT-Calculator . Pin actual reviewed revision and solver environment; do not assume compatibility with all MHz bands.

## Validation pipeline
1. Independent data quality: clipping, TX current, calibration drift, repeated background, camera pose/timing quality, per-frequency coverage. These are upstream gates, not implemented by this offline module.
2. Unconstrained weighted least squares on calibrated complex observations at one frequency. Check rank 6, condition, redundancy, noise-normalized residual and noise-only component uncertainty. Report thresholds as provisional. Real and imaginary noise assumed independent with equal per-row standard deviations; pose/calibration/model errors require further uncertainty propagation.
3. Independent FEM reference bank: known exterior geometry, wall thickness, conductivity range and permeability, mesh convergence, solver version, frequency grid, unit and phasor convention, object-to-table rotation. Reference tensor transforms as R M R^T. Convert rad/s to Hz explicitly. Compare full tensors only in common frames; for unknown orientation use appropriate rotational invariants (future). Do not arbitrarily normalize away amplitude or match eigenvalues by index near crossings.
4. Compare relative Frobenius distance to all eligible candidate tensors. A match is consistency with a candidate, not a unique identification or a confidence probability. If no candidate is eligible, return unavailable. A mismatch can be geometry/alloy uncertainty, bad model, calibration or bad measurement; do not automatically reject the measured data.
5. Next-best measurement: rank physically feasible candidate design rows by rank improvement and weakest observable singular value after noise weighting. Recommend candidate index only; candidate fields and poses come from independently validated geometry. Future: use predictive uncertainty, held-out residuals and expected information gain for frequency choices.
6. Test against independent repeat measurements and reference standards; quantify false acceptance/rejection and calibrate any confidence probabilities on held-out specimens.

## Reference interchange contract (offline v0.1)
Each reference record: reference_id, frequency_hz, frame_id, units="m^3", phasor="exp(+jwt)", real and imag 3x3 arrays, mesh_converged=true, model_domain_valid=true, provenance. These Boolean gates are externally supplied claims, not proof from code. Production manifest must additionally record mesh hash, convergence study, solver commit, conductivity S/m, permeability, dimensions m, thickness m, rotation and simulation error bounds. Importer from actual MPT-Calculator output not yet implemented; prepare records explicitly after reviewing convention. No FEM is executed by this module.

## Interpretation
- REMEASURE_GEOMETRY: rank/conditioning failure; add diverse poses.
- ADD_REDUNDANCY: six equations are sufficient algebraically, not for residual validation.
- CHECK_MEASUREMENT: investigate repeated captures, drift, coil model, pose and noise estimates.
- INVERSION_CONSISTENT: residual/geometry gates pass, not absolute physical accuracy.
- REFERENCE_CONSISTENT: compatible with at least one eligible reference under configured distance tolerance.
- INVESTIGATE_MODEL_OR_MEASUREMENT: inspect both measurement and model assumptions before deciding whether to rescan.
- REFERENCE_UNAVAILABLE: no compatible simulation; no simulation verdict.

## High-frequency and research safeguards
Use solid/hollow pairs and conductivity standards first. Build a reference ensemble over thickness and alloy ranges rather than one nominal material. Confirm mesh resolution relative to skin depth and validity of eddy-current approximation, dipole model and instrument calibration. Use full-wave model if needed. Compare against holdout poses, independent scans and standards; no tuning on test specimens. Keep simulation-assisted decisions separate from raw/complex/MPT classification to avoid material-label leakage. A cached POD bank is the practical real-time architecture; live FEM is optional offline refinement, not promised real-time.

## Status
Offline numerical diagnostics, reference contract and synthetic tests added. Actual solver integration, reference dataset, calibration, uncertainty envelope, continuous acquisition and experimental validation remain open.

## Relaxation physics
`validate_relaxation(result)` checks a unified result against the eddy-current bound of the stated object and reports observable and unobservable relaxation ranges separately. It blocks unassessed results, unbounded pulse results, contradicted priors, unidentified spectra and amplitudes above the enclosing sphere. See [identifiability](unified-identifiability.md).

## AI-AMPT closed loop
Measure → Validate → Recommend → Re-measure → update evidence. The current weighted inversion, reference comparison and next-pose ranking are deterministic baseline methods, not trained AI. Future AI agent orchestrates qualified tools, and learned adaptive policies may be compared against numerical experimental design. Preserve raw observations, independent validation, operator control and explicit stopping criteria.
