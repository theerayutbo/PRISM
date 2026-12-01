# Unified platform — API guide

All quantities are SI. `exp(+jwt)`. Tensors are `m = M H`, m^3 in frequency domain and
m^3/s for step-off decays. Component order is `xx, yy, zz, xy, xz, yz`. Transforms are
`T_destination_source`.

## Raw captures to a tensor

```python
from prism.unified import Excitation, PoseCapture, process
from prism.multisine import design
import numpy as np

ms = design(np.geomspace(2e3, 9e4, 10), sample_rate_hz=125e6/128, samples=16384, peak_v=0.08)
ex = Excitation("MS-MPT", ms)
scan = [PoseCapture(pose, sample_record, air_record) for ...]   # one per pose
result = process(scan, ex, probe, position_m=r_object, calibration={f_hz: complex_factor, ...},
                 dc_limit=0, saturation_v=0.95)
```

- `sample_record` and `air_record` are `prism.simulate.RawRecord`: `rx_v` (channels, periods,
  samples) in ADC volts, `current_a` (periods, samples) in amperes, and the same pose.
- `calibration` maps every excited frequency to the measured complex receive factor. A
  missing frequency raises. There is no interpolation.
- Pass `bounds=((x,y,z),(x,y,z))` instead of `position_m` to estimate the position. Check
  `result.quality["position_identifiable"]` before using it.
- `dc_limit=0` states that the object is nonmagnetic. Leave it out if you do not know. A
  nonzero limit is a symmetric 3x3 tensor.
- Every pose needs a matched air record. `background_tolerance=(metres, degrees)` relaxes the
  equal-pose rule only where a background map justifies it; the gap used is reported.
- `air_after` records need an explicit `max_air_drift` (ohm, or volts at the coil for TD-MPT).
- `result.quality["signal_evidence"]` lists warnings per record and what the method cannot
  test. `result.quality["relaxation"]["ok"]` must be true before any conversion.
- `object_prior=ObjectPrior(...)` states size, permeability and conductivity limits with their
  sources. A pulse result has no absolute spectrum without it: see
  [identifiability](unified-identifiability.md). `to_fd_interval` gives the interval over every
  relaxation the prior allows. `slowest_rate_rad_s` was removed and raises.

## The four excitations

| Method | `design` | Notes |
|---|---|---|
| FD-MPT | list of `stepped_sine.Tone` | one record per tone; reference method |
| MS-MPT | `multisine.MultisineDesign` | odd bins; distortion and leakage evidence per record |
| CH-MPT | `chirp.ChirpDesign` + `analysis_hz` | periodic sweep; per-frequency confidence |
| TD-MPT | dict: `current`, `half_samples`, `gates`, `holdoff_s`, `rx_pole_hz` | `current` is a `SampledCurrent` or `"measured"` |

## Relaxations

```python
from prism.dsrf import fit_fd, fd_to_td, td_to_fd, fit_tensor_fd, eigen_report
decay, fit, supported = fd_to_td(omega, lam, t)             # scalar principal value
back = td_to_fd(t, decay, omega, dc_limit=0.0, bounds=rate_bounds(prior))   # nothing supported without bounds
back["supported"], back["supported_imag"], back["intervals"], back["not_identifiable"]
tensor_fit = fit_tensor_fd(omega, tensors, sigma=std, dc_limit=0)
eigen_report(tensors)["common_frame_supported"]
```

## Identifiability

```python
from prism.relaxation_bounds import NONMAGNETIC, ObjectPrior, Quantity, rate_bounds
prior = ObjectPrior(Quantity.around(0.008, 0.03, "calliper"), NONMAGNETIC, Quantity.around(2e7, 0.05, "eddy meter"))
r = process(scan, ex, probe, position_m=p, dc_limit=0, object_prior=prior)
q = r.quality["identifiability"]
q["ranges"]["observable"], q["ranges"]["unobservable_slow"], q["status"], q["recommendations"]
from prism.physics_validator import validate_relaxation
validate_relaxation(r)["blocking"]
from prism.unified import combined_assessment
assessment, more = combined_assessment([pulse_result, low_frequency_result])
```

## Finite pulses

```python
from prism.pulse import rect_factor, train_factor, SampledCurrent, inverse_correct
rect_factor(zeta, 50e-6)                                   # Eq. 22 of Simic et al. (2023)
train_factor(zeta, 50e-6, period_s=956e-6, polarity="bipolar")
SampledCurrent(t, i).factor(zeta, t_zero_s=0.0)            # any measured current
SampledCurrent(t, i).response_matrix(zeta, t_obs)          # current tail still flowing
```

## Choosing a waveform

```python
from prism.waveform_optimizer import deterministic_baseline, bayesian_optimise, AdaptivePlanner, benchmark
best = deterministic_baseline(scene)                       # reproducible, physics only
bo = bayesian_optimise(scene, budget=120, seed=0)          # online surrogate, not trained
benchmark(scene)                                           # matched evaluations, no verdict
```

Put `object_prior` into the `Scene` to add the identifiability term and longer pulses.
`AdaptivePlanner.status()` returns `MEASURE`, `ADD_MEASUREMENT`, `STOP_SUFFICIENT` or
`STOP_BUDGET` with the predicted error; `followups()` lists what to add and its predicted effect. The prediction comes from the model, not from data.

## Comparing and matching

`compare(a, b, domain="fd"|"td", align="none"|"principal")` works only on the common
supported band and needs equal frames unless `align="principal"`.
`match_references(result, bank)` returns distances. It returns no probability.
`dumps(result)` / `MPTResult.from_json` round-trip schema 2.0. Loading re-checks units, order,
principal values and relaxation terms, refuses any record that claims physical validation, and
clears mesh and domain flags.

## Command line

| Command | Purpose |
|---|---|
| `python -m prism.unified_benchmark --output-dir D [--quick] [--mpt-calculator P]` | synthetic benchmark and gates |
| `python -m prism.scan_dashboard --unified [--unified-object-prior prior.json]` | dashboard at `/unified`, existing view at `/` |
| `python -m prism.unified_integration --output-dir D --spatial-python P` | cross-process MCP mock |
| `python -m prism.reference_library --mpt-calculator P --output-dir D` | references and FD-to-TD |

## Instrument contract (`prism.waveform/1.0`)

Tools: `get_waveform_capabilities`, `get_generation_status`, `validate_waveform`,
`preview_waveform`, `capture_synchronised`, `stop_generation`. Names follow the proposed
RedPitayaCore-MCP waveform-engine brief (Core `c9d9637`). Core does not implement them yet;
if it chooses other names, `prism.waveform_contracts.TOOLS` is the only place to change.

A waveform is sent as parameters, never as samples. Both sides hash the synthesised period
on a 2^-20 V grid, so a different synthesis is an error. A record must carry the measured
and calibrated current channel, the window bracket, the trigger and the timestamp source. The
measured current has to look like the stated waveform, and the source labels have to agree.
