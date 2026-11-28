# Hardware-facing software handoff — staged, no automatic live RF

## Implemented interfaces
- Core `rp_instrument_stop`: process-lifetime latch; in mock returns MOCK_STOPPED.
  Live idle path requests OUT1 OFF and checks SCPI readback. Busy means current
  finite operation may finish; not emergency stop, no claim of physical RF absence.
- `MCPWindowAdapter`: actual mock MCP transport, one NPZ window per decision.
  `LiveFiniteWindowAdapter` implements a future single finite SCPI sweep path,
  independent profile, reserved total burst airtime and per-call timeouts.
  `LIVE_CONTINUOUS_RELEASED=False` is deliberately closed. Do not bypass it.
- `PoseLog`: incremental complete JSONL frames, refuses truncation/replacement,
  nonmonotonic times or stale coverage. `OnlineMockFusion` joins each window
  before scheduling the next. `OnlineLiveFusion` is staged for already recorded
  live captures with external evidence, and cannot command a board.
- `live_timing.possible_window/bounded_pose`: conservatively expand host command/
  poll brackets with measured ADC timing bounds, camera offset and uncertainty.
  Check pose coverage, frame gaps, reprojection, measured spatial error and
  independently enforced speed/angular limits. Not a hardware timestamp.
- `live_replay.air_entry/fuse_recorded`: match live air map by fixture, calibration,
  clock, settings, age, spatial/orientation error budgets, then compute calibrated
  response and design row. Returns mode=replay, not certified physical MPT.
  Each supplied validation identifier is external provenance, not proof.
- `run_windows`: scheduler -> finite acquisition -> fusion -> monitor -> next
  decision; stop on green, operator request, budget or error. Stop controller
  latches and records evidence; failed readback gives STOP_UNCONFIRMED. No retry
  of failed excitation. Timeouts bound host waiting only; they are not watchdogs.

## Local online mock
Install all three updated repos in local environments. Run:
```sh
python -m prism.hardware_mock --config examples/continuous.mock.json --output-dir captures/online-001 --core-python /path/to/core/.venv/bin/python --spatial-python /path/to/spatial/.venv/bin/python
```
Dashboard (second terminal):
```sh
python -m prism.scan_dashboard --session-dir captures/online-001/session
```
For operator mock stop create captures/online-001/STOP. The producer owns the
stop decision. Identical synthetic air/specimen data must NOT turn green;
a positive synthetic green demonstration is still `prism.adaptive_session --raw-mock`.
The integration runner explicitly checks the Core latch refuses subsequent
mock acquisition. It waits for the bounded camera mock session to finish.
CI pins the updated Core revision and checks online MCP transport.
Targeted local timing and pose log tests: 4 passed on source/test files with
matching Git blob hashes. New adapter and replay tests are written; actual
MCP transport, full CI and recorded-live fixture tests not executed here.

## Release checklist (real hardware)
1. Confirm official SCPI app and exclusive control; check ADC range/jumpers,
   protected load, grounding, single finite waveform and actual stop on scope.
2. Characterize hardware timing bracket relative to actual sample window.
   Measure camera exposure timing, jitter, clock mapping, spatial error and
   enforce credible probe speed bounds. Validate error budgets independently.
3. Acquire real air map and calibrated reference specimen; verify current
   sensing, RX phase, geometry, dipole domain, background drift and noise.
4. Verify stop/readback, physical output absence, independent hardware
   cutoff/watchdog and safe response to link loss, process failure and busy
   acquisition. Host latch is not a physical emergency stop.
5. Run supervised one-frequency bench and compare continuous with stationary
   measurements. Review actual stop latency and false green rate. Only then
   review release gate and enable hardware mode; no unattended RF.
The current build does not run a live continuous acquisition session or
assert physical validation. Actual FEM and full CI remain separate tasks.
