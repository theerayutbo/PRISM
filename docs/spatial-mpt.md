# Stationary spatial MPT — P1 pilot

## Workflow
1. Qualify the fixed-pose SCPI pilot in docs/day-one-bench.md. Use a characterized TX current reference, RX channel response, actual input headroom and independent complex calibration.
2. Print and measure marker boards using Spatial-Tracking-MCP. Calibrate camera intrinsics, actual table and head geometry, and head-to-probe transform. Validate position and orientation against independent physical references.
3. Measure T_probe_tx and T_probe_rx separately and the known specimen centre in the table frame. The specimen must return to the same position and orientation when removed for background; keep the fixture, cables and probe stationary at each pose.
4. At each pose, record at least three accepted pose records (prefer logs bracketing each EMI acquisition), then collect a fixed-pose air-before/sample/air-after session using prism.experiment. Process it to spectrum.json. Explicitly check the probe does not move throughout the sequence, including unobserved intervals. Retain original logs and session IDs. If it moves, repeat that pose. Stationary association is manual, not validated continuous time synchronization.
5. Repeat for at least seven well-separated poses; more redundancy is recommended. Vary radial distance and angle; avoid assuming a single circle provides full rank. Do not assume seven poses guarantee rank six.
6. Construct a scan config and run:
   `python -m prism.spatial_mpt --config scan.local.json --output tensor-spectrum.json`

## Configuration contract
- mode: mock or live; specimen_id, fixture_id, emi_calibration_id, spatial_calibration_id, layout_id must match inputs.
- stationary_acquisition_confirmed: true only after actual physical confirmation.
- specimen_center_table_m: three coordinates in the same measured table frame.
- T_probe_tx, T_probe_rx: proper 4x4 rigid transforms (metres); maps local coil coordinates into probe coordinates. Local +z is the positive winding normal.
- tx_loop, rx_loop: radius_m, turns (optional integer), min_wire_clearance_m (optional; default 1 mm). Current in ideal circular coincident turns; PCB tracks, shields, ferrite and cable currents are not modeled.
- pose_quality: max_translation_m, max_angle_deg, max_reprojection_px (positive, based on independent validation).
- poses: list of {pose_id, spectrum, pose_log, fixed_during_air_and_sample_confirmed}; paths relative to config. Each spectrum must have the same frequencies and units ohm. Each pose must have its own independent air references and acquisition session. Pose logs use Spatial-Tracking-MCP schema 1.0.
- tensor_calibration_by_hz: exact frequency string keys, {complex_factor: [real,imag], component_noise_ohm: positive}. The factor must be independently obtained from known reference measurements; no assumed unity factor in live use. Noise is the component standard deviation for the transfer-impedance estimate; it excludes unmodeled systematic effects.
- inversion_quality: optional max_condition and max_normalized_rms (provisional defaults).
- reference_bank: optional list of converted reference records as defined in physics-validator.md.
- Live mode additionally requires bench_validation_id, spatial_validation_id, field_model_validation_id, dipole_domain_validation_id and reference_calibration_id. These are external evidence identifiers, not proof supplied by software.

## Forward model and limits
The numerical loop kernel computes H/I by integrating the Biot–Savart law, with a quadrature convergence check. It is a magnetostatic filament approximation. Validate coil field maps, actual current path, wire clearance, finite object size vs field variation and quasi-static validity for every frequency before physical inversion. Do not infer that 20 MHz is validated just because the generator can tune there.
Under the exp(+jwt) convention and stated winding normal, the open-circuit transfer impedance is -j omega mu0 h_rx^T M h_tx. The independently measured complex factor maps that ideal transfer impedance to the calibrated measurement. RX loading, winding sign and phase must be verified; do not double-apply electronics calibration. The solver works in the table frame and uses noise-weighted complex least squares. Simulation comparison is advisory only. Rank and residual gates are not proof of correct MPT.
The synthetic test exercises the same forward/inverse equations, so it checks numerical consistency, not independent physical accuracy. The existing Spatial MCP moving mock is not a stationary experiment.

## Remaining P1 gaps
Automated multi-position acquisition with paired pose logs; calibrated actual PCB/wire geometry and field maps; independent stationarity/timing validation and reference-specimen benchmark. Continuous freehand scanning requires validated hardware event timestamps or independent timing map, and per-pose background strategy. Do not use host completion time as trigger time. Candidate pose ranking is a numerical API, not a motion controller or a live GUI.
