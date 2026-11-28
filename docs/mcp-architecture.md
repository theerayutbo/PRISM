# MCP-native PRISM architecture

## Data Fabric
- RedPitayaCore-MCP owns instrument operations. Reuse official instrument APIs where available; no second hardware controller in PRISM. Current Core README exposes bounded tone bursts, uncalibrated SDR I/Q and diagnostics, not a verified coherent dual-channel calibrated EMI capture or MPT service. Request capabilities upstream before integration.
- Spatial-Tracking-MCP owns camera calibration and pose acquisition. Initial backend OpenCV ArUco/AprilTag dictionaries, multi-marker table/head and ChArUco intrinsics. Future native AprilTag, ARKit, encoder and motion capture.
- Both services write local high-rate records; MCP is control plane, not a sample-by-sample data bus. Clock domains must be proven common or mapped with a validated offset and uncertainty. Do not use RPC arrival time as sample/exposure time.

## Ontology
A Measurement links specimen, capture, frequency, pose, calibration, sensor geometry, background, and clock mapping. Raw waveform data remain immutable. The pose record is SI metres, quaternion xyzw and T_table_probe (maps probe coordinates into table coordinates), with layout and calibration IDs. Explicit coil-to-probe transforms map both TX and RX separately. The table frame also anchors specimen position. Camera midpoint timestamp is only a proxy for exposure; validation is mandatory.

The offline join uses nearest pose, a maximum temporal gap, clock ID, spatial calibration ID, layout ID, a measured timestamp correction, and a validation reference. Mock data are separated from physical data. This first baseline does not interpolate or establish true synchronization. Reject out-of-range capture times, duplicates and missing quality evidence. Each frequency requires adequate independent pose diversity.

## Intelligence
Validated complex response V_RX/I_TX, background and complex calibration; field model and symmetric MPT inversion; raw/complex/MPT comparisons; uncertainty and classification. LLM orchestrates jobs and explains results, numerical kernels perform estimation. No model-generated measurements. Initial FD pilot stays fixed-pose; optical scanning follows qualified acquisition and independent position/latency validation. Apply rank/conditioning and residual checks per frequency.

## Acceptance
1. Synthetic pose/capture association tests; reject missing or mismatched clock domain and excessive time gap.
2. RedPitayaCore capability contract: actual current reference and receiver channels sampled coherently, acquisition timestamps, stable phase reference, no clipping, safe and bounded drive. Pin a reviewed revision before use.
3. Spatial calibration: measured marker geometry and rigid offsets, independent metric pose accuracy, held-out views, measured camera latency and jitter; document validation ID.
4. Record both streams concurrently on a common host or independently validated clock map. Fixed-pose reference then freehand/spiral scans; compute field geometry and propagate timing/position uncertainty.
5. Validate calibrated MPT against known reference specimen, then compare classification representations.
