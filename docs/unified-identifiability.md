# Identifiability of relaxations

Synthetic and theoretical work only. Nothing on this page has been measured on an object.

## The rule

A relaxation that the data cannot show is not treated as absent. Three questions are answered
separately and reported separately:

| Question | Answer comes from | Reported as |
|---|---|---|
| Which rates are possible? | physics of the stated object | `excluded_slow_below`, `bounds` |
| Which rates would these data show? | detection test on the data | `observable`, `unobservable_slow`, `unobservable_fast` |
| Which numbers do not depend on what is hidden? | profile likelihood over every allowed spectrum | `status`, `bands`, `intervals` |

Without a stated object nothing is excluded, `unobservable_slow` starts at zero, and a pulse
scan has no absolute spectrum, however complete its decay looks.

## Physics bound

Module `prism.relaxation_bounds`. For eddy currents the slowest decay time is the maximum of a
Rayleigh quotient over divergence-free currents inside the metal. It can only grow when the
body, its conductivity or its permeability grows. A body inside a sphere of radius `a`, with
`sigma <= sigma_max` and `mu_r <= mu_max`, therefore has no relaxation slower than that sphere:

    zeta_min >= y1(mu_max)^2 / (mu0 mu_max sigma_max a^2)      y1 = pi ... 4.4934

A sphere known to fit inside the metal gives an upper bound on the slowest rate. Amplitudes
are bounded the same way: each principal value of the total is at most that of the enclosing
sphere, `2 pi a^3 + 4 pi a^3 (mu_max-1)/(mu_max+2)`.

Inputs are intervals with a source, a kind (`measured`, `datasheet`, `assumed`, `universal`)
and a coverage. The hard bound uses the pessimistic ends. Percentiles of the bound and the
weakest input are reported. An unknown conductivity falls back to the best room-temperature
metal (6.4e7 S/m). Permeability has no such limit and must be stated.

Assumptions written into every result: linear isotropic material, eddy-current regime, constant
temperature, all metal inside the stated sphere, and for the upper bound that a solid sphere
fits and that its slowest mode couples to a uniform field. The upper bound is reported, never
used to exclude anything.

```json
{"outer_radius_m": {"low": 0.0075, "high": 0.0085, "source": "calliper, 3 readings", "kind": "measured", "coverage": 0.95},
 "relative_permeability": {"low": 1.0, "high": 1.0, "source": "magnet test", "kind": "assumed", "coverage": 1.0},
 "conductivity_s_m": {"low": 1.8e7, "high": 2.2e7, "source": "eddy-current meter", "kind": "measured", "coverage": 0.95},
 "inner_radius_m": null, "shape": "unknown", "notes": []}
```

The bound is as certain as its inputs: `confidence` is a lower limit for the chance that every
upper end holds, and intervals below 90 percent coverage are refused. `RateBounds` are accepted
only together with the prior they follow from, by `process`, `assess` and `td_to_fd` alike, and
FEM rates only as `bounds_with_fem` made them.

A wrong prior gives a wrong bound. Two safeguards: the data are tested against it
(`prior_test`, summed over the principal directions, limit 4; a contradicted bound is dropped and
nothing absolute is reported), and it is printed with the result. The limit is a trade: when the bound is exactly true, with no margin, about 7 percent of synthetic
scans exceed it. Held-out sweep, 60 synthetic pulse scans of random spheres whose stated size was
wrong by 8 percent rms and conductivity by 35 percent rms: 27 identified, worst error at any point
of an identified band 14 percent, next 7 percent. One of the 27 rested on a false bound (error
6 percent). In the sweep used to choose the limit, a false bound had passed at limit 5 with an
error of 16 percent. So a slightly wrong prior can pass, and everything reported is conditional on
the stated object.

**DC limit.** A pulse holds no DC information. `NONMAGNETIC` means mu_r at most 1.005, so M(0) is
zero within 0.4 percent of the amplitude. Any other
object may have M(0) anywhere between zero and the DC response of its enclosing sphere, and that
whole range belongs to the interval of Re M. An assumed `dc_limit` only moves the point estimate;
it is refused if the stated object cannot have it. A spectrum shows its own DC limit as a free
unknown, and the validator blocks an assumed one that the spectrum does not allow. A pulse cannot
test the statement "nonmagnetic", and the validator says so on every such result. In a synthetic
check (7.5 mm, 3.3e7 S/m, stated nonmagnetic) mu_r 1.02, 1.1 and 1.3 gave errors of 4 to 5, 10 to 11
and 24 to 27 percent inside the identified band, without any blocking flag. Cold-worked stainless
steel reaches 1.1: use `WEAKLY_MAGNETIC` or measure low frequencies.

## FEM reference bank

`bounds_with_fem` reads MPT-Calculator sweeps at run time, scales their slowest significant rate
by `1/(sigma a^2)` (exact at fixed shape and permeability), and takes each enclosing radius from
the mesh shipped with the case. Cases are used only if the permeability lies inside the stated
interval.

All six upstream validation sweeps respect their own sphere bound:

| Case | slowest significant rate / bound |
|---|---|
| sphere | 1.01 |
| dual bar | 4.3 |
| stepped tetrahedron | 4.5 |
| key, mu_r 4 | 30 |
| thin disc, mu_r 32 | 36 |
| key, mu_r 141 | 131 |

So the bound is tight for compact bodies and very cautious for thin ones. The slowest rate is
read at 0.1 and 1 percent of the cumulative amplitude; the table shows 1 percent. Weaker and
slower terms exist: at 0.01 percent the key with mu_r 141 is 50 times above its bound, not 131.

The FEM bank constrains what is *plausible*: `plausible_slowest` gives the range of similar objects
beside the possible range, and orders the follow-up measurements. It never moves the bound,
qualified or not. A first version let a qualified sweep raise it; a review showed that an object
of the same shape with another permeability inside the stated interval can be 70 times slower.

## Observable range

A rate is observable if a term of the threshold amplitude (20 percent of the smallest total the
data allow), added to the fit there, cannot be explained by terms at least a quarter decade
away: misfit above 9. This is a test of detection, not of resolution. The quarter decade and the
20 percent are engineering settings.

## What counts as identified

For every frequency and time the profile likelihood finds the range of the quantity over **all**
nonnegative relaxation spectra on the allowed rates that fit within delta chi2 = 4. No smoothness
or sparsity is assumed. The candidate grid has 64 rates per decade; with 16 the intervals of
few-pole objects were too narrow.

The decision is made in the principal directions, from the full covariance, so it does not depend
on the frame the tensor is written in. A value at a point is `identified` if the widest interval
of the three directions is within 10 percent of the largest principal value there. Each principal
value also has a status against its own size (`principal`), because a weak axis can be unknown
while the tensor is known. `absolute` needs both the real and the imaginary part.
`unidentified` means unbounded, or no DC limit.

Coverage of the truth: 94 to 100 percent for spheres (120 noise draws per case, five frequencies
and four times), above 88 percent for single poles at noise 1e-3 to 1e-5 of the unit decay, after
candidates are added around the poles in use. In review the intervals agreed with an independent
SLSQP solution within 0.05 percent (scripts outside the repository); the tests check them without a
solver, against a spectrum built to fit as well. A solver that fails returns no bound. Rates that leave no trace, such
as those beyond the receiver, stay in the problem and are limited by the amplitude bound alone.
Outside the frequency and time window of the data nothing is identified. The intervals contain noise only. In the
[benchmark](benchmarks/unified-benchmark.md) the median coverage of the pulse intervals was 100 percent with
and without coil-model error, 89 percent in one joint case. Larger pose or calibration errors are not in them.

## What happens with it

- `process(..., object_prior=...)`: intervals, ranges, flags and recommendations in
  `result.quality["identifiability"]`. `to_fd` raises unless identified and masks the rest. `to_td`
  masks times at which the decay is conditional; `axis_status` in the JSON says the same.
- No single DSRF term is identified on its own, and the JSON says so. `term_status` only says
  whether a rate lies in the observable range; the dashboard draws the others in grey. Nor is the
  DC limit: `dc_limit_interval_m3` is the range the stated object allows, and
  `dc_limit_identified` stays false.
- `component_std` of a decay is never smaller than half the identifiability interval where that is
  finite. Where it is not, the value is `conditional` and its std is noise only.
- A saved pulse record loses its verdict: the gates are not in the file, so nothing in the file
  is believed. A saved spectrum is judged again, without the prior the file claims. A reference
  read from a file is not an exact decay, whatever its domain.
- **Physics Validator** (`validate_relaxation`): blocks on an unassessed result, an unbounded
  pulse, a contradicted prior or DC limit, data sets that contradict each other, a relaxation
  model that does not fit, an unidentified spectrum, an amplitude above the enclosing sphere or
  terms below the bound. Warns on partial bands, weak axes, conditional times, unobservable ranges
  and a FEM bank that disagrees.
- **Sufficiency**: tenth criterion, for spectra and decays. The whole reporting band must be
  identified and the validator must not block.
- **Waveform engine**: a score term (`-log10(half width / 10 percent)`) for the slowest sphere the
  prior allows, longer pulses and windows in the search space, and a planner that answers
  `ADD_MEASUREMENT` instead of `STOP_SUFFICIENT`. The planning case is not the worst case: an
  object with less amplitude is harder. A passing prediction is a necessary condition.

## Follow-up measurements

`recommend` and `AdaptivePlanner.followups()` propose a longer pulse, an extended window, and
low-frequency stepped sine or multisine, aimed at the physics bound; earlier gates and higher
frequencies for objects that are faster than the window, and also where the most that relaxations
above the observable range can add accounts for a width above the tolerance (earlier gates for
pulse data only); and more signal when noise is what is missing. `followups()` also predicts each
on the bench model. A setting beyond the instrument limits stays in the list with what blocks it.

`combined_assessment([pulse, low_frequency])` fits both data sets jointly with one unknown DC
limit. Low frequencies measure the real part directly, so they identify it even without a prior.
Data sets that cannot come from one object identify nothing, and the same data given twice is an
error. Relaxations below the lowest tone remain unobserved and are still listed.

## Review record

Independent reviewers, three rounds (2026-11-30 and 2026-12-01), synthetic data only.

Round 1: two blockers and twelve major faults, all reproduced. A magnetic object with an assumed zero
DC limit became green; the prior was tested on the mean only and a conductivity error of 2.9 passed;
a pulse record stripped of its model kept its verdict; spectra went green while the validator blocked;
the imaginary part was ignored; the verdict depended on the lab frame; `to_td` had no mask; the grid
was too coarse; a fragment of the band was enough; small objects crashed the recommendations.

Round 2: those blockers closed. One new blocker, present since the first version: rates beyond the
receiver or far above the first gate were dropped from the intervals, so a correct prior could give a
wrong identified spectrum (errors 9 to 22 percent in the cases built to show it). Four majors: the
recommendation for a possibly magnetic object was to average longer; intervals counted as identified
outside the measured window; dashboard panels were stale between assessments; "nonmagnetic" was a
statement without uncertainty. All were fixed and have regression tests.

Round 3, a new reviewer on the round 2 fixes: all eight hold in the code. Two majors: the blocker fix
had no test that failed when it was reverted, and a spectrum relabelled as a reference in a file kept
an exact decay. Five minor faults: the stale label was untested; a failed assessment broke the page;
`td_to_fd` and `assess` accepted bounds or FEM rates that do not follow from the prior; the DC limit
of a nonmagnetic prior was called identified; the fast-side reason and recommendations were untested
and given regardless of cause. All were fixed with regression tests, and 21 mutations of the fixed
code are caught. Left to the owner: a wrong "nonmagnetic" statement only warns (a sphere with
relative permeability 1.1 gives 10 to 12 percent error and still passes); the grid top of 1000 times
the window has no test; gaps between joined windows count as measured. **The fixes of round 3 have
not been reviewed again.**
