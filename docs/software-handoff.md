> Update 2026-11-30: the CI gaps described below are closed for the mock path (runs 46095518701 and
> 46095518744). FEM execution and all hardware items are still open. See [unified-audit](unified-audit.md).

# Software commissioning and hardware handoff

## Local closed-loop software demonstration

Install PRISM with `python -m pip install -e '.[test,instrument]'`.

```sh
python -m prism.adaptive_session --raw-mock --output-dir captures/raw-demo --interval 0.1
```

In a second terminal (while the producer is running or after it stops):

```sh
python -m prism.scan_dashboard --session-dir captures/raw-demo
```

Open http://127.0.0.1:8765. The dashboard follows the producer's actual state;
it does not independently control acquisition. To request an early mock stop,
create the file captures/raw-demo/STOP while the session runs. The producer
checks it between windows. This is not a hardware emergency stop.

The output directory must not exist before capture. It contains raw NPZ/pose
JSONL pairs (air and sample), observations.jsonl, state.json, and
tensor-report.json. Everything is explicitly synthetic. Use a fresh path
for every experiment.

## Verified targeted software tests, 28 Nov 2026

Six pytest cases executed locally from manually transferred source files
whose Git blob hashes matched the repository: adaptive-session green gate,
budget/operator-stop cases, three analytical sphere tests, and the raw
waveform integration test. The full repository was not cloned or tested.
Raw mock run: 93 accepted observations, zero rejected, 186 NPZ files,
31 observations per frequency at 100 kHz, 1 MHz, and 13.56 MHz; all ranks
6 and condition approximately 6.07. Relative Frobenius recovery errors
approximately 0.1304%, 0.1284%, 0.0913% respectively. These are synthetic
self-consistency results using the same ideal coil field in the forward
and inverse models, not independent physical performance. The simpler
synthetic producer passed with 81 observations (27 per frequency).
No real board or camera was used. The entire CI suite and three-process MCP
integration are not yet verified. Local direct GitHub network and Colab
access were unavailable.

## FEM workflow

The new FEM runner invokes the explicitly pinned reviewed MPT-Calculator
checkout in an isolated local environment. First inspect a plan:

```sh
python -m prism.fem_runner --config examples/fem-sphere.plan.json
```

Only run with reviewed upstream geometry, materials and settings in a
dedicated solver checkout and environment with Netgen/NGSolve installed:

```sh
python -m prism.fem_runner --config examples/fem-sphere.plan.json --solver-root /path/to/MPT-Calculator --output captures/fem-sphere-001 --execute --acknowledge-trusted-code
```

The example geometry must be inspected for actual material and size before
use. The runner exports native CSV and records provenance but deliberately
sets mesh_converged and model_domain_valid false. Repeat with independently
refined meshes/orders and compare with prism.solver_benchmark; for a
homogeneous nonmagnetic sphere supply radius and conductivity. The benchmark
accepts candidate_dir, native_phasor, native_units, optional sphere
(radius_m, conductivity_s_m), and optional comparison_dir in JSON. It never
automatically certifies mesh convergence or model validity.
Only import a qualified result into the reference bank after documenting
independent convergence/domain evidence. Actual FEM execution remains
unverified: NGSolve is not installed in the current test environment.

## Bench commissioning (operator-supervised)

1. Update the three repos and run their full offline suites; run concurrent MCP mock pilot.
2. Follow docs/day-one-bench.md and Core SCPI acceptance guide. First verify
   physical load, grounding, input range, protected cabled loopback, trigger,
   synchronized channels, amplitude/phase, bounded output and actual stop.
3. Calibrate current reference, relative RX phase, actual coil geometry and
   field model over a qualified band. Acquire repeated fixed-pose air and
   known reference specimens before scanning unknown objects.
4. Validate camera intrinsics/marker geometry, actual probe offsets and
   position/orientation errors; characterize ADC trigger and camera exposure
   timing relative to the same clock. Measure drift and motion tolerances.
5. Compare continuous scan against stationary reference. Use the numerical
   gates only after independent physical calibration and validation.
6. Live continuous hardware producer, timing-qualified fusion, independent
   hardware cancellation/energy ceilings and physical green certification
   remain gated and require implementation/verification against measured
   hardware behavior. Do not bypass mock-only checks. Material classifier
   training/evaluation also needs independent labeled data.

This handoff does not assert that every software task is finished. It
distinguishes tested offline numerical software from actual FEM execution,
full CI and continuous hardware integration.

## Four-package software follow-up

- Cross-repo workflow: `.github/workflows/integration.yml` installs the pinned Core and Spatial versions, runs all three pytest suites and checks actual stdio MCP mock output (nonempty, expected frequencies, zero corrected response, no green). This workflow is configured, not yet observed passing; Core's own lint, mypy and security checks are retained separately.
- Local rerun: six previously transferred numerical tests passed. GitHub direct DNS unavailable; mcp and ngsolve unavailable locally. The full suite, real MCP subprocesses and FEM were not executed here.
- FEM input planning: `python -m prism.fem_cases --output-dir captures/fem-cases` creates 54 unsolved cases (three metals, nominal conductivity ±20%, solid and closed shells with 10%/25% radius walls, two boundary mesh resolutions). Default radius 5 mm and four frequencies 100 kHz–1 MHz are assumptions. Inspect geometry and material configuration before execution. Use a fresh dedicated pinned solver checkout for each run. Run `python -m prism.fem_runner --config captures/fem-cases/copper-100-solid-h1.json --solver-root /path/to/MPT-Calculator --output captures/fem-result-001 --execute --acknowledge-trusted-code`. Refined volume meshes, air domain, frequency validity and actual material parameters must be validated. No FEM bank is claimed until real outputs and evidence exist.
- Classification: `python -m pip install -e '.[test,classification]'` then `python -m prism.material_benchmark --output-dir captures/classification-demo`. The exact benchmark source blob ed325ca9d1da44e6d7206f8ff7a821325534c659 ran locally using 288 synthetic rows, 72 paired physical-parameter groups, six feature sets and three frequency subsets. Solid sphere analytic and hollow attenuation proxy are synthetic; no evidence about true shells or hardware. Raw features use fixed 128-sample eight-cycle windows; experimental input requires explicit preprocessing and verified labels. E1 is a flattened-waveform logistic baseline, not a CNN, and E5 uses separately sorted real and imaginary eigenvalues, not paired complex eigenvalues. Use same four stratified grouped splits for all feature sets and bands; models are trained only on fold training samples. No classifier for measured metal is certified.
