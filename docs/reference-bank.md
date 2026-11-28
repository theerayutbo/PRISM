# AI-AMPT native reference bank and adaptive frequency planner

## Reviewed upstream
MPT-Calculator default branch 23Oct2025; observed head
ddb99c2abee02b832ede30f8703c4e3a157c5424.
Reviewed FullSave.py and PODSave.py (Functions/Saving) and TensorPlotter.py:
native Frequencies.csv stores angular frequency (rad/s); Tensors.csv stores
N x 9 complex coefficients in row-major tensor order, including the total
tensor rather than only N0. Full and POD sweeps use the same output contract.
https://github.com/MPT-Calculator/MPT-Calculator

## Import a previously computed run
Prepare a separate simulation metadata JSON recording solver="MPT-Calculator",
reference_id (unique per material/geometry case), geometry_id, mesh_sha256,
solver_commit (40 hex), convergence_evidence, domain_evidence, provenance,
mesh_converged=true, model_domain_valid=true, native_tensor_units ("m^3" or
"mm^3"), native_phasor ("exp(+jwt)" or "exp(-jwt)"), R_table_object (proper 3x3
rotation), conductivity_s_m, relative_permeability and validated_max_omega_rad_s.
Include dimensions, wall thickness, mesh resolution, solver/POD error,
convergence study and material uncertainty in the supporting provenance.
Do not copy example evidence or invent validation IDs. Current importer accepts
one homogeneous conductivity/permeability summary per case.

```sh
python -m prism.reference_bank --data-dir /path/to/Results/.../Data --metadata copper-solid.local.json --frequencies 100000 1000000 --output copper-solid.reference.json
```

For multiple runs create a local manifest with frequencies_hz and runs:
each run contains data_dir and metadata, relative to manifest directory.
Then run:
```sh
python -m prism.reference_bank --manifest reference-bank.local.json --output reference-bank.json
python -m prism.scan_dashboard --replay observations.jsonl --frequencies 100000 1000000 --reference-bank reference-bank.json --require-reference
```
Use --mock-replay for synthetic observations, and only synthetic-compatible
references in that case. Imported native data are not automatically compatible
with an arbitrary specimen or mock signal. Select applicable independently
computed geometry/material/pose cases before use. No optimization of a reference
against the same measured tensor is treated as independent validation.

The importer checks frequency matching (rad/s to Hz, tight numeric tolerance,
no interpolation), symmetry, rotation, unit and phase conversion; retains
input file hashes and solver/mesh provenance. If Eddy-current_breakdown.txt
exists its angular frequency can only tighten the supplied validated limit.
Evidence flags are asserted by the operator, not proven by software. No FEM
or POD computation is launched; actual solver installation and mesh runs
are separate tasks.

## Adaptive frequency planner
The scheduler skips bands that have passed numerical gates, ranks deficient
bands by observability and independent measurement counts, balances attempt
counts and recommends REVIEW for measurement/reference anomalies. If all
frequency gates pass it recommends STOP_NUMERICAL_PASS; exhaustion of an
attempt budget recommends STOP_BUDGET. These are advisory actions, not board
commands or validated energy limits. Dashboard counts replay rows as attempts;
real acquisition must count actual hardware attempts, including dropped
windows. Simulation mismatch only blocks green after numerical sufficiency;
--require-reference additionally blocks green if no eligible reference exists.
No FEM fit replaces the unconstrained tensor. Current tolerance is provisional.

## Incremental UI source
`python -m prism.scan_dashboard --mock-follow /path/to/observations.jsonl --frequencies 100000 1000000`
follows complete appended mock JSONL lines with bounded reads. Producer must
append, not replace/truncate, the file. The dashboard shows next-frequency
advice, reference status and numerical stop state. It does not drive the
producer or stop a physical instrument. Current concurrent MCP mock still
writes fused observations after acquisition; live streaming fusion remains
to be implemented. Hardware timing, safety, continuous calibration and
independent physical validation are still release gates.
