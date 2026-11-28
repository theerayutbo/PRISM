# Research roadmap
## H1–H4
- H1: paired solid/hollow specimens with matched exterior show decreasing calibrated response difference over some frequency band.
- H2: inter-material separation remains measurable in that band; a high-frequency loss of sensitivity is an explicit competing hypothesis.
- H3: direct complex response or learned waveform features may match tensor features for fixed geometry; tensors may improve pose robustness.
- H4: vision-referenced scanning can recover a stable full tensor if the field model is valid and the design matrix well-conditioned.

## Milestones and acceptance gates
1. Offline physics: skin depth and finite-thickness screening calculations; synthetic phasor and tensor recovery unit tests. No measured evidence.
2. Bench qualification: identify probe, measure impedance/return loss and transfer function; verify current sensing and receiver linearity across frequency, safe levels and cable phase. Gate: repeatable background and calibrated reference response with uncertainty.
3. Fixed-pose FD pilot: sweep overlapping 100 Hz–100 kHz reference band where hardware supports it, then 100 kHz–1 MHz, 1–5 MHz, 5–20 MHz only where qualified; include 13.56 MHz as exploratory. Start with paired solid/hollow samples, thickness series and measured conductivity standards. Gate: independent repeats, quantified drift/SNR and matched-pair effect sizes.
4. FEM: use MPT-Calculator or a verified eddy-current/full-wave solver as appropriate. Sweep conductivity, wall thickness and outer dimensions separately; mesh convergence including skin depth; validate against analytical spheres and reference measurements. Do not call planar screening a 3D FEM simulation.
5. Optical scan: rigid dual-coil head, table and head markers, calibrated camera, marker-to-coil transform, time alignment. Begin with fixed poses, then freehand/raster/spiral. Gate: pose error propagation, rank six, singular values, condition number and held-out residuals.
6. TD: independently qualify pulse driver, input protection, current turn-off, ringing and usable gates; retain actual pulse waveform and model finite pulse effects. Compare FD/TD over qualified common bandwidth.
7. Classification: compare raw waveforms, complex spectra, engineered features, calibrated FD/TD tensors and fusion; grouped nested validation by specimen (and held-out geometry/alloy/session); macro-F1, confusion matrices, repeatability, uncertainty calibration, rejection and measurement time.
8. Reproducibility: frozen protocol, versioned calibration, synthetic and shareable measured dataset manifests, reproducible figures and manuscript.

## Primary outcomes
Pre-register paired within-material hollow-vs-solid distance and between-material distance using noise-scaled complex features. Estimate specimen-level bootstrap intervals and choose frequency bands on training/validation data only. Report held-out performance and uncertainty; do not select bands using test labels. Include fixed-geometry direct response baseline before inversion.

## MCP-native integration (v0.1 baseline)
Adopt [MCP architecture](mcp-architecture.md): RedPitayaCore-MCP for instrument acquisition, Spatial-Tracking-MCP for optical pose, PRISM for ontology and deterministic scientific analysis. Reuse upstream capabilities rather than duplicate drivers. The offline pose join is an initial implementation; synchronized coherent EMI acquisition remains an upstream dependency. Before continuous scan, validate the clock map, camera latency, rigid transforms, pose accuracy and per-frequency observability. Fixed-pose frequency sweep remains the first physical experiment.

## H5 — AI-Assisted Adaptive MPT Measurement (AI-AMPT)
Investigate whether independent FEM reference ensembles and numerical observability diagnostics reduce failed scans without introducing simulation bias. See [Physics Validator](physics-validator.md). Offline prototype added: weighted inversion diagnostics, reference comparison, next-pose ranking. Next: pin MPT-Calculator revision, import native full tensors with explicit frequency/unit/phase/frame conversion, benchmark sphere and solid/hollow pairs, quantify reference uncertainty across conductivity and wall thickness, validate on independent measurements. Then integrate live advisory guidance (never force measured results to fit simulated values). Compare false acceptance/rejection and rescans against a measurement-only baseline; calibrate any probability of correctness on held-out physical specimens.

Compare fixed scanning, deterministic adaptive design, simulation-assisted design, and future learned policies under matched measurement budgets. Report tensor error against independent references, uncertainty, acquisition time and false acceptance/rejection; keep AI advisory and operator-supervised.

## Fixed-pose pilot implementation
Instrument ownership remains upstream in RedPitayaCore-MCP. NPZ import, bracketing air correction, complex current-reference/RX calibration, local MCP capture orchestration and synthetic regression tests are implemented. See [day-one runbook](day-one-bench.md). Before live use, verify the actual SCPI server, common trigger, output stop, units, headroom, phase calibration and bench repeatability. Full MPT and camera synchronization are not gates for collecting fixed-pose spectra.

## P1 spatial pilot implementation
Spatial-Tracking-MCP now generates metric printable ArUco and ChArUco sheets. PRISM adds circular-loop field quadrature and stationary multi-pose MPT inversion with optional reference comparison and candidate pose ranking. See [spatial MPT contract](spatial-mpt.md). Manual pairing of pose logs and fixed-pose spectra is deliberate; independent calibration, real coil validation, continuous timing and automated acquisition remain open.

## Continuous scan UX — preferred workflow
Replace operator-led fixed-position scanning as the eventual UX with freehand acquisition until all numerical gates pass (fingerprint-style coverage and green indicator). Fixed-position remains the reference experiment. Incremental scan monitor, local mock/replay dashboard and regression tests implemented. Next: bounded concurrent acquisition, validated timing and motion budgets, spatial background map, per-frequency integration, and safe operator-supervised stop; see [continuous scan plan](continuous-scan.md).

## P2 native reference and adaptive scheduling implementation
Native MPT-Calculator sweep CSV import and multi-case bank builder are implemented; actual NGSolve FEM/POD runs, independent mesh/domain evidence and reference spectra are pending. Advisory frequency scheduler prioritizes nonpassing bands, balances attempts, and recommends review or stop. Dashboard can follow appended synthetic observations and show reference status. Hardware producer, continuous live fusion and independent stop/energy interlocks remain pending. See [reference bank guide](reference-bank.md).
