# PRISM fixed-pose pilot — operator runbook

## Status and prerequisites
This is a new research implementation, not hardware-qualified. Use the official
SCPI instrument backend in RedPitayaCore-MCP, not the SDR backend at the same
time. Do not switch firmware/FPGA automatically. Read the upstream SCPI acceptance
guide first: https://github.com/theerayutbo/RedPitayaCore-MCP/blob/main/docs/SCPI_INSTRUMENT.md
Confirm board mode, physical ADC range/jumpers, attenuation/protection, grounding,
load and current sensing before any excitation. First test an attenuated cabled
loopback and a single qualified frequency under supervision. Confirm actual
finite burst duration, termination, common-trigger alignment and volts/counts.
Do not proceed if any hardware or SCPI readback is uncertain.

## Install and mock
Use Python 3.11+ in PRISM and an independently installed RedPitayaCore-MCP env.
```sh
python -m pip install -e '.[test,instrument]'
python -m pytest -q
python -m prism.experiment capture --config examples/fixed-pose.mock.json --output-dir captures/mock-001 --core-python /absolute/path/to/RedPitayaCore-MCP/.venv/bin/python
python -m prism.experiment process --manifest captures/mock-001/manifest.json --output captures/mock-001/spectrum.json
```
The mock instrument generates the same deterministic response for air and sample;
background subtraction should therefore be approximately zero. This tests the
data path, not material separation. New output directories only; raw NPZ files
are kept intact, journal logs completed sweeps. No data are uploaded.

## Live pilot after independent bench acceptance
Copy mock config locally; set mode=live, unique specimen and fixture IDs,
bench_validation_id referencing documented acceptance, actual stationary-fixture
confirmation, only qualified frequencies, measured headroom and reference
thresholds. Do not reuse example thresholds as validated limits. Start with one
frequency. Configure RP_HOST, RP_MODE=live, RP_ALLOW_SCPI=true, RP_ALLOW_RX=true,
RP_ALLOW_TX=true, RP_TX_MIN_HZ, RP_TX_MAX_HZ, RP_SCPI_MAX_VPK and RP_TX_MAX_SECONDS
in operator-local environment as documented upstream. Invoke capture with --live
and a new local output directory; the terminal requires CONFIRM before each
finite sweep. If any fault occurs, stop and inspect the board manually; cleanup
cannot guarantee output state after a communication fault. Never run unattended.

For each specimen: air before, specimen at fixed geometry, air after. Repeat
with matched solid and hollow exterior dimensions, then different materials.
Record alloy, dimensions, thickness, temperature and fixture in a separate
lab notebook/manifest. Preserve all raw samples. A new session is required per
specimen. The pipeline checks matched settings, exact frequencies, reference
amplitude, clipping headroom, split-window consistency and air drift. Completion
timestamps are used only for fixed-position drift interpolation, not sample or
camera timing. No live spatial fusion or full tensor computation in this pilot.

## Complex calibration
Without a calibration record, output is dimensionless (V_IN1/V_IN2 minus air),
not conductivity, ohms or MPT. IN2 must be a characterized current reference
for conversion to ohms. The calibration object requires calibration_id,
fixture_id, mode, provenance, phasor="exp(+jwt)", and frequencies_hz keyed by
decimal frequency strings. Each frequency has complex [real,imag] values for
reference_v_per_a (recorded IN2 volts / actual TX amperes) and rx_correction
(true RX volts / recorded IN1 volts). Obtain both independently using the same
gain, sample rate, cables, sensing chain and fixture; no default unity factors
for real measurements. In live mode each frequency entry must also contain an
instrument_settings object matching capture metadata: decimation, sample_rate_hz,
units, gain1, gain2, requested_amplitude_vpk, averaging and burst_cycles.
This produces background-corrected transfer impedance,
not calibrated MPT. Coil fields, induction factor and reference specimen
calibration are additional steps.

## Outputs
- raw/*.npz: untouched instrument waveforms and metadata.
- plan.json, journal.jsonl, manifest.json: provenance and grouping.
- spectrum.json: complex response, amplitude, phase, air drift, repeatability,
  per-capture fit quality and SHA-256. No claim of physical accuracy.
