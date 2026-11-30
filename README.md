# PRISM

Broadband electromagnetic material identification using calibrated EMI responses, optional magnetic polarizability tensor (MPT) inversion, and optical pose tracking.

Research hypothesis: find a frequency band that suppresses sensitivity to internal cavities while preserving material discriminability. This is a hypothesis, not an established result.

Initial focus: non-ferrous metal specimens (copper, brass, aluminium), stepped-sine excitation, paired TX/RX measurements, fixed geometry first. Later: optical scanning, pulse induction, and representation comparisons.

## Unified adaptive MPT platform (v0.2.0)

Four excitation methods in one offline pipeline: stepped sine, pulse induction, multisine and
chirp. Implemented, tested and simulated on synthetic raw data. **Hardware-unverified.**

- [Architecture](docs/unified-architecture.md) · [Identifiability](docs/unified-identifiability.md) · [API](docs/unified-api.md) · [Commissioning gates](docs/unified-commissioning.md) · [Limitations and reviews](docs/unified-limitations.md) · [Literature](docs/unified-literature.md) · [Audit](docs/unified-audit.md)
- [Benchmark report](docs/benchmarks/unified-benchmark.md): synthetic only, with a forward model that differs from the inverse; negative results included.
- Dashboard: `python -m prism.scan_dashboard --unified`, then http://127.0.0.1:8765/unified. Green means ten explicit sufficiency criteria hold. It is not a probability that the material is right.
- Physics-based optimisation with an online surrogate. No trained model. In the benchmark the Bayesian search beats random search but not the deterministic baseline.
- Live waveform use is refused in code. See the commissioning gates.

## Research documentation
- [Literature review](docs/literature-review.md)
- [Roadmap and acceptance gates](docs/roadmap.md)
- [Measurement protocol](docs/measurement-protocol.md)

## Offline baseline (v0.1.0 modules)
Python 3.11+:

```sh
python -m pip install '.[test]'
python -m pytest -q
python -m prism
````

Modules: `prism.physics` (skin depth, screening threshold, planar surface impedance), `prism.signal` (complex sinusoid fit, current-normalized response and background subtraction), `prism.mpt` (rank-checked symmetric tensor inversion from calibrated fields). CI runs offline tests. No hardware is activated, no real-world performance is claimed, and no unpublished samples or licensed papers are included. Probe qualification, acquisition integration, optical tracking, FEM and classifiers are future milestones.

## MCP-native integration
- [RedPitayaCore-MCP](https://github.com/theerayutbo/RedPitayaCore-MCP): instrument control; coherent calibrated dual-channel capture still to be verified/extended.
- [Spatial-Tracking-MCP](https://github.com/theerayutbo/Spatial-Tracking-MCP): local optical tracking, ChArUco calibration and pose records.
- [Architecture and validation gates](docs/mcp-architecture.md): Data Fabric → Ontology → Intelligence. `prism.pose_join` implements an offline quality-gated nearest-pose association and separate TX/RX transforms; not hardware synchronization. No physical acquisition or camera is started by PRISM.

## AI-Assisted Adaptive MPT Measurement (AI-AMPT)
[Physics Validator](docs/physics-validator.md) adds offline noise-weighted MPT inversion diagnostics, matching reference-tensor comparison, and rank/singular-value-based next-pose recommendations. MPT-Calculator is the planned independent FEM reference provider. The current module accepts explicitly converted reference records, not native solver files; it does not run FEM or report calibrated probabilities.

AI-AMPT is the research workstream for adaptive measurement planning and quality assessment. The initial baseline is deterministic; learned policies and agent orchestration are planned, subject to independent validation.

## Fixed-pose acquisition pilot
[Day-one bench runbook](docs/day-one-bench.md): use the new RedPitayaCore SCPI instrument MCP, not a duplicated PRISM driver. `python -m prism.experiment capture` orchestrates air-before, sample repeats, air-after in a single local session; mock is default, live requires explicit opt-in and human confirmation each sweep. `python -m prism.experiment process` imports NPZ, checks sinusoid fit/headroom/settling and matched settings, subtracts bracketing background and optionally applies independent complex current-reference/RX calibration. No physical validation or MPT claim from fixed-pose data. Install `python -m pip install -e '.[test,instrument]'` for the optional MCP client.

## Spatial MPT pilot (P1)
[Stationary spatial MPT](docs/spatial-mpt.md): circular-filament Biot–Savart field model, multi-pose calibrated FD tensor inversion, sampled-pose stationarity checks and numerical candidate-pose ranking. Each pose needs its own matched background and independently qualified calibration. Use `python -m prism.spatial_mpt --config scan.local.json --output tensor-spectrum.json`. Continuous synchronization, actual coil field validation and automatic multi-pose acquisition remain pending.

## AI-AMPT fingerprint-style continuous scan UI
Run `python -m prism.scan_dashboard` and open http://127.0.0.1:8765 for a local synthetic demonstration. The incremental monitor evaluates independent pose coverage, per-frequency rank, condition, residuals, monitoring holdout, noise-only uncertainty and tensor stability. Green means numerical sufficiency only. Recorded replay is supported; real continuous acquisition is not yet enabled. See [continuous scan design and hardware gates](docs/continuous-scan.md).

## Concurrent MCP mock integration
[Continuous integration pilot](docs/continuous-integration.md) connects bounded synthetic RedPitayaCore windows and flushed Spatial MCP pose logs on one local clock, then checks motion, signal and spatial background before replay in AI-AMPT. Real continuous RF acquisition remains blocked pending hardware timing and safety qualification. Run `python -m prism.continuous_mock` with the documented mock config and local Python environments.

## Native MPT-Calculator reference bank and adaptive scheduling
[Reference bank guide](docs/reference-bank.md): import Full FEM/POD sweep CSV results, convert angular frequency, phase, units and object orientation, and build multi-case banks with mesh/solver provenance. The dashboard supports optional mandatory references, advisory next-frequency selection and append-only mock observation follow. No solver execution or hardware control is implied.

## Adaptive scan commissioning

See [software handoff and hardware acceptance](docs/software-handoff.md). Run `python -m prism.adaptive_session --raw-mock --output-dir captures/raw-demo` and `python -m prism.scan_dashboard --session-dir captures/raw-demo` in separate terminals. The offline raw-to-MPT adaptive workflow and the CI suite on the mock path pass; actual FEM execution and live continuous hardware integration remain unverified.

## Four-package validation follow-up
Cross-repository mock CI is configured in [integration.yml](.github/workflows/integration.yml), pinned to reviewed Core and Spatial commits. CI covers the stdio MCP transport on the mock path only. Generate 54 unsolved material/shape/refinement FEM cases using `python -m prism.fem_cases --output-dir captures/fem-cases`. The local generator tests passed; actual Netgen/NGSolve runs remain pending. Run grouped classification via `python -m prism.material_benchmark --output-dir captures/classification-demo` after installing the classification extra. Local targeted tests: 10 passed, including FEM case-generation and classification checks; this is not the full repository suite. See [software handoff](docs/software-handoff.md).

## Hardware interface staging
[Hardware interface handoff](docs/hardware-interface-handoff.md): actual online mock MCP adapter, incremental pose stream, recorded-live calibration/timing fusion and stop controller. Run `python -m prism.hardware_mock` with local Core and Spatial Python environments. Live finite-window path is staged behind a closed hardware release gate. MCP transport is covered by CI in mock mode; board behaviour is not qualified.
