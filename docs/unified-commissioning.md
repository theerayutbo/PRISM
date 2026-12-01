# Hardware commissioning and acceptance gates

No gate in this file has been passed. A cabled loop without a coil was measured once
([report](benchmarks/cabled-rf-loop.md)); it closes no gate, but it shows why H8 needs
a multisine: at 0.005 to 0.02 of full scale the outputs of two boards had odd-order products from -6 to -24 dBc. Each gate needs a named operator, a date, raw data and a
signed result before the next one starts. Software never closes a gate by itself.

## Software still to be written before live use

1. RedPitayaCore-MCP: the waveform contract tools. Core's own brief keeps them offline until
   reviewed. The current instrument server has sine bursts, 4096 samples and a 0.1 V ceiling.
2. PRISM: a live `WaveformClient`. It is refused in code and does not exist.
3. Hardware timestamps. The present trigger bracket is a host command and poll interval.
4. Board identity by MAC address before every transmission. Link-local addresses swap on restart.

## Gates

| Gate | Question | Evidence | Software check |
|---|---|---|---|
| H1 Current sense | Is the current channel right in gain, phase and bandwidth from 100 Hz to 200 kHz, and for the pulse edge? | comparison with an independent probe; calibration ID | `current_sense.calibration_id` is required in every record |
| H2 Receive chain | What is the complex receive factor per frequency, and the RX poles? | injection or known mutual inductance; repeat on another day | calibration table; `rx_pole_hz` |
| H3 Channel timing | What is the RX/current skew? 200 ns alone costs 2 to 3 percent in the simulated FD family and stops FD-to-TD conversion | common-mode injection | `channel_skew` scenario in the benchmark |
| H4 Output and stop | Do finite bursts end, and does stop remove the output? | oscilloscope on the coil | `StopController`; OFF is never inferred from a timeout |
| H5 Receiver recovery | When is the receiver usable after turn-off, and is the ADC dithered by noise? | air transients at all gains | `first_usable_s`; see quantisation note |
| H6 Coil geometry | Do the fields match the coil model over the scan volume? | field map or known sphere at many poses | residual gate; `FORWARD` versus filament gap |
| H7 Pose | What are the pose error, probe offsets and latency? | stage or ruler reference; validation ID | `PoseUncertainty` has no default |
| H8 Linearity | Are even and odd distortion lines at the noise floor at the chosen amplitude, and do gain and phase stay constant over the envelope? | amplitude series in air, with a multisine and not only a tone | multisine distortion report |
| H9 Reference objects | Do spheres of known size and conductivity reproduce the closed form within the stated uncertainty? | at least two materials and two sizes, blind | `compare` against `sphere_spectrum` |
| H10 Method agreement | Do the four methods agree on one specimen within combined uncertainty? | same poses, same day | `compare` pairwise |
| H11 FEM | Are the reference cases converged and inside the eddy-current limit? | mesh and order refinement | `mesh_converged` and `model_domain_valid` stay false until supplied |
| H12 Classification | Does it hold on held-out specimens, sessions and geometries? | pre-registered grouped split | none; the synthetic number is not evidence |

## Error budget from simulation (for planning only)

See [the benchmark](benchmarks/unified-benchmark.md). For the simulated 3 cm coils at about
4 cm range, pose error dominates: 1 mm with 0.3 degrees costs about 17 percent in the tensor and
3 mm with 0.5 degrees about 54 percent. `td_mpt.pose_uncertainty` propagates a measured pose
error. A 2 mm error in the assumed object position costs about 12 percent. Both trip the residual
gate. A constant 3 percent receive-gain error costs 4 percent and trips nothing, so H2 cannot be
replaced by any software check.

Quantisation: a 14-bit converter that is not dithered by noise distorts late pulse gates
systematically, and repeats cannot show it. The software now adds it to sigma. Set the gain so
that noise dithers at least one LSB, and check it in H5.

Pulse spectra: a pulse scan alone has no absolute real spectrum. Before a pulse scan, write
down the object limits (enclosing size, conductivity, permeability, each with its source) and
pass them as `object_prior`. If the result still lists possible but unobservable slow
relaxations, take the recommended measurement: longer pulse, extended window, or low-frequency
stepped sine or multisine. See [identifiability](unified-identifiability.md). In H9, test the
bound itself: a known sphere must relax no slower than its own bound, and stating half its
size must be refused.

## Order of work on the bench

1. Follow `docs/day-one-bench.md` with the existing sine path (H1, H2, H4, H8).
2. Stationary poses and a known sphere, stepped sine only (H6, H9).
3. Multisine and chirp on the same poses, compare with stepped sine (H10).
4. Pulse: receiver recovery and current edge first (H3, H5), then H9 and H10.
5. Tracking and moving scans last (H7).
