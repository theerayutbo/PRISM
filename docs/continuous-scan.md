# AI-AMPT continuous scan — fingerprint-style acquisition

## Desired operator workflow
Place specimen on nonconductive reference fixture, calibrate and collect a
validated empty-fixture background. Start scanning, move the probe freely
across different radii/angles, keep distance/orientation in qualified bounds.
UI accumulates accepted positions and frequency-specific measurement quality
rather than displaying a fake material fingerprint. Guidance indicates missing
directions, insufficient independent measurements or measurement/model mismatch.
Green means all required frequency gates pass. Operator can stop; live controller
must terminate excitation at a safe boundary. No LLM decides ADC timing.

## Implementation now: local synthetic demo and recorded replay
`python -m prism.scan_dashboard` starts a local loopback web server; open
http://127.0.0.1:8765 in a browser. Synthetic observations use a dipole field
and known tensor plus seeded noise; no FEM or real hardware.
`python -m prism.scan_dashboard --replay scan.jsonl --frequencies 100000 1000000`
replays independently prepared observations. The server never activates hardware.
The screen advances to green only if all required frequencies reach
NUMERICAL_PASS; a replay can also end incomplete. Pause is a local replay
control. The map is accepted XY positions, not proof of full tensor observability.

## Numerical gates (provisional, must calibrate experimentally)
Per frequency: independent fit groups (default >=18), disjoint monitoring
holdout groups (>=6), rank six, condition <=1000, noise-normalized fit and
monitoring holdout RMS <=2, component noise-only relative uncertainty <=10%,
relative tensor change <=5% for three consecutive new-fit checks. No repeated
RPC polling is counted. Reference-bank mismatch blocks green if references
are supplied; lack of a compatible reference is not evidence of agreement.
Reference comparison is advisory, never forces measured tensor to match FEM.
No uncertainty estimate here includes unknown systematics; thresholds are
engineering defaults, not confidence probabilities. Holdout is used for
adaptive stopping; independent final validation data must remain untouched.

## Observation contract
JSONL each row: schema_version="1.0", mode="mock" or "replay", observation_id
(unique), frequency_hz, spatial_group (independent upstream spatial bin),
role="fit" or "holdout" assigned in advance, design_row (six real components
in xx,yy,zz,xy,xz,yz order), observation=[real,imag] (calibrated y=A@m),
component_sigma (positive independent real/imag noise SD), position_table_m
(x,y,z), and externally qualified booleans signal_ok, pose_ok, timing_ok,
background_ok, calibration_ok, field_model_ok. Every accepted group is counted
once per frequency; no fit/holdout group overlap. These flags and groups are
upstream assertions, not a validation performed by the monitor. Preserve raw
waveforms and provenance in separate logs. No live mode accepted currently.

## Real continuous acquisition — required before enabling hardware
1. RedPitayaCore-MCP: bounded high-rate acquisition session with repeated finite
   tone windows and actual acquisition event timestamps, coherent TX current/RX,
   validated settled windows. Current host command/poll bracket is not adequate
   as an exact sample timestamp. Quantify latency, jitter and motion error.
2. Spatial-Tracking-MCP: long-running pose stream with measured exposure delay,
   common clock mapping and calibrated metric error. Match windows to pose
   trajectory, reject tracking loss and excessive motion during each window.
3. PRISM: validated spatial/frequency background strategy (probe-mounted
   direct coupling may be nearly invariant, but table, cables and lift-off
   may vary). Empty-fixture background map or repeated reference checks;
   do not subtract an arbitrary single air capture while moving.
4. Validate field and dipole domains, noise, phase calibration, motion/pose
   uncertainty and spatial grouping. Start slow with one qualified frequency;
   interleave frequencies rather than assume all frequencies share a pose.
5. Stream qualified rows into the monitor, record invalid windows, enforce
   hardware time/energy ceiling and human emergency stop independently of UI.
   Add next-best pose/frequency using candidate field rows from validated
   reachable geometry; no motor commands. Current guidance() ranks candidates
   numerically but UI only shows general scanning advice.
6. Compare continuous vs stationary measurements against independently
   calibrated standards; quantify false green/false rescan rate. Enable physical
   acceptance only after separate validation. Do not enable unattended RF.

The current mock/replay green gate does not certify physical accuracy or
command hardware shutdown. Continuous real-board capture integration remains open.
