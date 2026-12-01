# Known limitations and review record

## What two independent reviews changed

Two adversarial reviews (physics; safety, contracts and claims) were run on the branch, each
twice. They reproduced every finding with their own scripts. The main ones and their fixes:

| Finding | Fix |
|---|---|
| FD/TD conversion was wrong by up to 170 percent, inside its own "supported" band, for objects with relaxations slower than the window | slow candidates 2.5 decades below the sweep; absolute pulse spectra refused unless a physics bound excludes slower terms (first version: when the decay looked complete; replaced, see below) |
| The completeness check was made on the fitted model, which certified itself | made on the gates and on a wide fit |
| The green indicator used a median, accepted repeated data and kept its streak after a failure | every axis point, distinct poses by field separation, repeat detection, streak reset |
| The signal criterion was empty for three of four methods | evidence for every method, air records included, and a list of what cannot be tested |
| Undithered rounding made a quieter preamplifier report a more confident, wrong result | rounding enters sigma and does not average down |
| The planner counted waveforms that had never been used | only real segments count |
| Synthetic references were stored as FEM, and mock files could be relabelled as live | `REF-MPT`, file hashes for `FEM-MPT`, labels checked in both directions |
| CI could not fail on a failing test | explicit bash with pipefail |
| The benchmark truth was itself a finite relaxation model | closed-form objects |

## Limits that remain

1. **No MPT measurement exists.** No coil, camera or specimen was used. One
   [cabled loop](benchmarks/cabled-rf-loop.md) between two boards was measured; it has no object
   and forms no transfer impedance.
2. **The stated uncertainty is not a total uncertainty.** It holds noise, rounding, time zero,
   position covariance and a residual factor. Coil model, pose, calibration and dipole errors are
   systematic. In the baseline benchmark they make the true error about 3 to 6 times the stated
   value for the FD family, and about 20 times for the strongest signals.
3. **Pulse spectra.** Without a stated object the absolute spectrum of a pulse scan is always
   refused. The earlier rule accepted it when the decay looked complete; that assumed unseen slow
   relaxations were absent and was removed. With a stated object the result is only as good as
   that statement. The data can refute a prior that is clearly wrong, not one that is
   slightly wrong. The intervals hold noise only, so they understate the error wherever coil,
   pose or calibration errors dominate. The bound assumes a linear isotropic material at constant
   temperature; it is cautious by a factor of 4 to 130 for thin shapes.
   A pulse cannot test that an object is nonmagnetic, and a wrong "nonmagnetic" statement only
   warns. The identifiability code had three rounds of independent review; the fixes of the third
   were not reviewed again.
4. **Pose error dominates.** See the benchmark. For the simulated geometry, 1 mm and 0.3 degrees
   cost about 17 percent and 3 mm and 0.5 degrees about 54 percent. The residual gate tripped in
   every such run.
5. **Constant receive gain errors are invisible** to every residual check; 3 percent gain is 4
   percent tensor error with no warning.
6. **Distortion.** In-band distortion of a chirp, odd-order distortion of a pulse, third-order
   products on multisine tones, and any distortion under 0.3 percent are not detected.
7. **Dipole model.** An object extended over 6 mm cost about 1 percent here. Larger or closer
   objects need a generalised tensor, which is not implemented.
8. **Coil model.** Air-core loops. No ferrite, shield, ground, winding skin effect or soil.
9. **Optimiser.** Its utility is a prediction. In the benchmark the Bayesian search beat random
   search in 5 of 5 seeds and the deterministic baseline in 0 of 5. No AI advantage is claimed.
   Orientation is taken as known when material distance is computed, which is optimistic.
10. **Classification numbers are synthetic spheres.** They test the pipeline only.
11. **Files are checked for consistency, not authenticity.** A file forged consistently passes.
12. **The sufficiency thresholds are engineering settings**, not calibrated probabilities.
13. **Free-fit DC limit.** `lambda(0)` from a fit without `dc_limit` is unreliable when the sweep
    starts above the slowest relaxation.
14. **Core contract.** RedPitayaCore-MCP does not implement the waveform tools. Its own waveform
    brief (`c9d9637`) is a separate workstream; tool names may change.
