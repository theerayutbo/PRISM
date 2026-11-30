"""Build unified numerical references from MPT-Calculator sweeps.

Applies the exact eddy-current scaling laws (size, conductivity), converts FD to TD with
a chosen pulse, and validates what can be validated without hardware: the FEM sphere
against the analytic sphere, and the fitted DC limit against the FEM N0 tensor.

  python -m prism.reference_library --mpt-calculator ../MPT-Calculator --output-dir captures/library
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .analytic import sphere_spectrum
from .conventions import positive
from .dsrf import eigen_report
from .fem_reference import scale_sweep, upstream_validation_sweeps
from .pulse import rect_factor
from .unified import _plain, dumps, from_fem, to_td


def validate(sweeps):
    """Numerical checks only. They do not certify mesh convergence of other cases."""
    out = {}
    for name, s in sweeps.items():
        r = from_fem(s)
        row = {"relaxation_fit_residual": r.model.diagnostics["relative_residual"],
               "worst_row_leakage": eigen_report(s.tensors)["worst_row_leakage"], "source_hashes": s.source_hashes}
        if s.n0 is not None:
            free = from_fem_without_dc(s)
            row["dc_limit_error_vs_N0"] = float(np.linalg.norm(free-s.n0)/np.max(np.linalg.norm(s.tensors, axis=(1, 2))))
        if "sphere" in name and s.parameters["mu_r"] == [1.0]:
            p = s.parameters
            ref = sphere_spectrum(s.omega, p["alpha_m"], p["conductivity_s_m"][0])
            e = np.abs(s.tensors[:, [0, 1, 2], [0, 1, 2]]-ref[:, None]).max(1)/np.abs(ref)
            row["analytic_sphere_relative_error"] = {"median": float(np.median(e)), "max": float(e.max()),
                                                     "worst_omega": float(s.omega[int(np.argmax(e))])}
        out[name] = row
    return out


def from_fem_without_dc(sweep):
    from .dsrf import fit_tensor_fd
    fit = fit_tensor_fd(sweep.omega, sweep.tensors)
    return fit.C0+fit.C.sum(0)


def build(sweeps, *, sizes=(1.0,), conductivities=(1.0,), pulse_width_s=None, gates_s=None):
    """Scaled reference records. Each keeps the scaling history in its provenance."""
    records = []
    for name, s in sweeps.items():
        for a in sizes:
            for c in conductivities:
                q = scale_sweep(s, size=positive(a, "size"), conductivity=positive(c, "conductivity"))
                r = from_fem(q)
                rec = json.loads(dumps(r))
                rec["case_id"] = f"{name}-size{a:g}-sigma{c:g}"
                if gates_s is not None:
                    factor = None if pulse_width_s is None else (lambda z: rect_factor(z, pulse_width_s))
                    m, ok = to_td(r, np.asarray(gates_s, float), factor=factor)
                    rec["time_domain"] = _plain({"t_s": gates_s, "tensor_m3_per_s": m, "supported": ok,
                                                 "pulse_width_s": pulse_width_s,
                                                 "quantity": "step-off" if pulse_width_s is None else "finite pulse"})
                records.append(rec)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mpt-calculator", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--sizes", nargs="+", type=float, default=[1.0])
    p.add_argument("--conductivities", nargs="+", type=float, default=[1.0])
    p.add_argument("--pulse-width-s", type=float)
    a = p.parse_args()
    root = Path(a.output_dir)
    root.mkdir(parents=True, exist_ok=False)
    sweeps = upstream_validation_sweeps(a.mpt_calculator)
    if not sweeps:
        raise SystemExit("no validation sweeps found")
    v = validate(sweeps)
    (root/"validation.json").write_text(json.dumps(_plain(v), indent=2, allow_nan=False))
    rows = build(sweeps, sizes=a.sizes, conductivities=a.conductivities, pulse_width_s=a.pulse_width_s,
                 gates_s=np.geomspace(5e-6, 5e-4, 24))
    (root/"library.json").write_text(json.dumps(rows, allow_nan=False))
    print(f"{len(rows)} references from {len(sweeps)} FEM sweeps; no FEM was run")


if __name__ == "__main__":
    main()
