"""Physics bounds on the relaxation rates of a conducting object, with provenance.

Slowest rate, lower bound. In the magnetoquasistatic limit the slowest decay time is
    tau_1 = max over J of  W(J) / integral(|J|^2 / sigma)
with J divergence-free and tangential inside the conductor and
    W(J) = max over A of  2 integral(J.A) - integral(|curl A|^2 / mu).
Enlarging the body, its conductivity or its permeability can only increase tau_1. A body
that fits inside a sphere of radius a, with sigma <= sigma_max and mu_r <= mu_max
everywhere, therefore decays no slower than that sphere:
    zeta_min >= y1(mu_max)^2 / (mu0 mu_max sigma_max a^2),   y1 in [pi, 4.4935).
The same argument with a sphere *inside* the body gives an upper bound on the slowest rate
of the object, so the slowest mode lies between the two.

Amplitude. Polarisabilities are monotone in the domain as well, so each principal value of
sum C_k = M(0) - M(inf) is at most that of the enclosing sphere.

Assumptions, always reported: linear isotropic material, eddy-current regime, constant
temperature, one object (or all objects) inside the stated sphere. The inner bound also
assumes a solid sphere of that radius fits inside the metal.

This module states what is physically possible. It never states that a mode is absent
because it was not seen.
"""
import copy
from dataclasses import asdict, dataclass, field
import io
from pathlib import Path
import weakref
import zipfile

import numpy as np

from .analytic import sphere_relaxations
from .conventions import positive
from .dsrf import eigen_report
from .fem_reference import FEMSweep

MIN_COVERAGE = 0.9
KINDS = ("measured", "datasheet", "assumed", "universal")
# Best room-temperature metal is silver, about 6.3e7 S/m. Not valid for cold or
# superconducting objects.
UNIVERSAL_CONDUCTIVITY = 6.4e7


@dataclass(frozen=True)
class Quantity:
    """An interval with its meaning. `coverage` is the stated probability content of
    [low, high]; 1.0 means a hard interval."""
    low: float
    high: float
    source: str
    kind: str = "measured"
    coverage: float = 0.95

    def __post_init__(self):
        positive(self.low, "interval low")
        positive(self.high, "interval high")
        if self.high < self.low:
            raise ValueError("interval ends are reversed")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("every prior quantity needs a source")
        if self.kind not in KINDS:
            raise ValueError("unknown kind of prior quantity")
        if not 0.5 <= self.coverage <= 1:
            raise ValueError("coverage must be 0.5 to 1")

    @property
    def nominal(self):
        return float(np.sqrt(self.low*self.high))

    def sample(self, rng, n):
        """Lognormal with the interval as its central coverage; uniform in log if hard."""
        if self.high == self.low:
            return np.full(n, self.low)
        if self.coverage >= 1:
            return np.exp(rng.uniform(np.log(self.low), np.log(self.high), n))
        from scipy.stats import norm
        s = np.log(self.high/self.low)/(2*norm.ppf(.5+self.coverage/2))
        return self.nominal*np.exp(rng.normal(size=n)*s)

    @classmethod
    def around(cls, value, relative_std, source, kind="measured"):
        v, r = positive(value, "value"), positive(relative_std, "relative standard deviation")
        return cls(v*np.exp(-1.96*r), v*np.exp(1.96*r), source, kind, 0.95)


@dataclass(frozen=True)
class ObjectPrior:
    """What is known about the object before measuring it.

    conductivity None means unknown: the universal room-temperature limit is used for the
    lower bound and there is no inner bound. Permeability has no universal limit and must
    be stated. inner_radius_m is the radius of a solid sphere known to fit in the metal.
    """
    outer_radius_m: Quantity
    relative_permeability: Quantity
    conductivity_s_m: Quantity | None = None
    inner_radius_m: Quantity | None = None
    shape: str = "unknown"
    notes: tuple = ()

    def __post_init__(self):
        for q in (self.outer_radius_m, self.relative_permeability, self.conductivity_s_m):
            if q is not None and q.coverage < MIN_COVERAGE:
                raise ValueError(f"a bound needs intervals with coverage of at least {MIN_COVERAGE}")
        if self.relative_permeability.low < 1:
            raise ValueError("relative permeability below 1 is not supported")
        if self.inner_radius_m is not None and self.inner_radius_m.low > self.outer_radius_m.high:
            raise ValueError("inner sphere is larger than the outer sphere")

    @classmethod
    def from_dimensions(cls, lengths_m, length_std_m, *, relative_permeability, conductivity_s_m=None, solid=False,
                        convex_shape=None, source="dimensions measured on the object", shape="unknown"):
        """Outer sphere from a bounding box; inner sphere only for a solid box, ellipsoid
        or cylinder filling that box."""
        d = np.asarray(lengths_m, float)
        if d.shape != (3,) or not np.all(np.isfinite(d) & (d > 0)):
            raise ValueError("three positive lengths required")
        s = positive(length_std_m, "length standard deviation")
        r = float(np.linalg.norm(d)/2)
        dr = float(s*np.linalg.norm(d/np.linalg.norm(d))/2*np.sqrt(3))
        outer = Quantity(max(r-1.96*dr, r*.1), r+1.96*dr, source)
        inner = None
        if solid:
            if convex_shape not in {"box", "ellipsoid", "cylinder"}:
                raise ValueError("an inner bound needs a solid box, ellipsoid or cylinder")
            q = float(d.min()/2)
            inner = Quantity(max(q-.98*s, q*.1), q+.98*s, source+", solid "+convex_shape)
        return cls(outer, relative_permeability, conductivity_s_m, inner, shape)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        def q(x):
            return None if x is None else Quantity(**x)
        return cls(q(d["outer_radius_m"]), q(d["relative_permeability"]), q(d.get("conductivity_s_m")),
                   q(d.get("inner_radius_m")), d.get("shape", "unknown"), tuple(d.get("notes", ())))


# Copper, aluminium, brass, titanium. Not cold-worked stainless steel: use WEAKLY_MAGNETIC.
NONMAGNETIC = Quantity(1.0, 1.005, "object stated nonmagnetic", "assumed", 0.95)
WEAKLY_MAGNETIC = Quantity(1.0, 1.2, "austenitic steel or unknown alloy", "assumed", 0.95)


def sphere_slowest(radius_m, conductivity_s_m, mu_r=1.0):
    """Slowest rate of a homogeneous sphere (rad/s); l = 1 magnetic mode."""
    unit = float(sphere_relaxations(1.0, 1.0, float(mu_r), 1)[0][0])
    return unit/(float(conductivity_s_m)*float(radius_m)**2)


@dataclass(frozen=True)
class RateBounds:
    """lower uses the pessimistic ends of every interval. It is as certain as they are:
    `confidence` is a lower limit for the chance that all of them hold (union bound over
    the ends in use). The percentiles describe the same bound under the stated
    distributions; they are not a distribution of the true slowest rate.
    dc_max_m3 bounds each principal value of the DC limit M(0); 0 for nonmagnetic objects.
    """
    prior: ObjectPrior
    lower_hard: float
    lower_percentiles: dict
    upper_hard: float | None
    amplitude_max_m3: float
    dc_max_m3: float
    confidence: float
    assumptions: tuple
    sources: tuple
    weakest_input: str
    fem: dict = field(default_factory=dict)

    @property
    def lower(self):
        """The physics bound. FEM cases never change it: see `plausible_slowest`."""
        return self.lower_hard

    @property
    def nonmagnetic(self):
        """The stated permeability leaves at most 2 percent of the amplitude to M(0)."""
        return self.dc_max_m3 <= .02*self.amplitude_max_m3

    def plausible_slowest(self):
        """Where the slowest mode may lie, with the basis of each end named."""
        env = self.fem.get("envelope_rad_s")
        out = {"possible_rad_s": [self.lower_hard, self.upper_hard], "basis": ["enclosing sphere", "inscribed sphere"
                                                                              if self.upper_hard else "not bounded"]}
        if env is not None:
            hi = env[1] if self.upper_hard is None else min(env[1], self.upper_hard)
            lo = max(env[0], self.lower_hard)
            out["fem_rad_s"] = [lo, hi] if lo <= hi else None
            out["fem_status"] = "qualified" if self.fem.get("qualified_envelope_rad_s") == env else "advisory"
            if lo > hi:
                out["fem_note"] = "reference shapes do not agree with the stated inner sphere"
        return out

    def to_dict(self):
        return dict(asdict(self), lower=self.lower, plausible_slowest=self.plausible_slowest())


def rate_bounds(prior, *, draws=4000, seed=0):
    if not isinstance(prior, ObjectPrior):
        raise ValueError("ObjectPrior required")
    rng = np.random.default_rng(seed)
    sigma = prior.conductivity_s_m
    universal = sigma is None
    if universal:
        sigma = Quantity(UNIVERSAL_CONDUCTIVITY, UNIVERSAL_CONDUCTIVITY,
                         "upper limit of room-temperature metals", "universal", 1.0)
    mu, a = prior.relative_permeability, prior.outer_radius_m
    hard = sphere_slowest(a.high, sigma.high, mu.high)
    m = np.maximum(mu.sample(rng, draws), 1.0)
    if m.max() > m.min()*(1+1e-9):
        knots = np.geomspace(m.min(), m.max(), 17)
        unit = np.exp(np.interp(np.log(m), np.log(knots), [np.log(sphere_slowest(1.0, 1.0, k)) for k in knots]))
    else:
        unit = np.full(draws, sphere_slowest(1.0, 1.0, float(m[0])))
    s = unit/(sigma.sample(rng, draws)*a.sample(rng, draws)**2)
    upper = None
    if prior.inner_radius_m is not None and not universal:
        # Fastest possible for the slowest mode: smallest inner sphere, least metal.
        upper = sphere_slowest(prior.inner_radius_m.low, sigma.low, mu.low)
    dc = 4*np.pi*a.high**3*(mu.high-1)/(mu.high+2)
    spread = {"outer radius (squared)": 2*np.log(a.high/a.low), "conductivity": np.log(sigma.high/sigma.low),
              "permeability": np.log(mu.high/mu.low)}
    weakest = "conductivity (not stated, universal limit used)" if universal else max(spread, key=spread.get)
    assume = ["linear isotropic material", "eddy-current (magnetoquasistatic) regime", "constant temperature",
              f"all metal and all magnetic material lies inside a sphere of radius {a.high:.4g} m",
              f"relative permeability at most {mu.high:.4g} everywhere inside, nonconducting parts included",
              f"conductivity at most {sigma.high:.4g} S/m"]
    if universal:
        assume.append("not cryogenic and not superconducting")
    if upper is not None:
        assume.append(f"a solid sphere of radius {prior.inner_radius_m.low:.4g} m fits inside the metal")
        assume.append("the slowest mode couples to a uniform field (not guaranteed by the inner bound)")
    src = tuple(f"{k}: {q.source} [{q.kind}, coverage {q.coverage:g}]" for k, q in (
        ("outer radius", a), ("permeability", mu), ("conductivity", sigma), ("inner radius", prior.inner_radius_m))
        if q is not None)
    # Only the upper end of each interval is used, so half of its missing coverage counts.
    confidence = max(0.0, 1.0-sum((1-q.coverage)/2 for q in (a, mu, sigma)))
    return RateBounds(prior, float(hard), {f"p{int(p)}": float(np.percentile(s, p)) for p in (5, 50, 95)},
                      None if upper is None else float(upper), float(2*np.pi*a.high**3+dc), float(dc), float(confidence),
                      tuple(assume)+tuple(prior.notes), src, weakest)


def checked_bounds(prior):
    """RateBounds from an ObjectPrior, or a RateBounds that still matches its own prior. FEM
    rates are accepted only as bounds_with_fem made them."""
    if prior is None:
        return None
    if isinstance(prior, ObjectPrior):
        return rate_bounds(prior)
    if not isinstance(prior, RateBounds) or not isinstance(prior.prior, ObjectPrior):
        raise ValueError("object_prior must be an ObjectPrior, or RateBounds made from one")
    from dataclasses import replace
    if replace(prior, fem={}) != rate_bounds(prior.prior):
        raise ValueError("these bounds do not follow from their own prior")
    made = _WITH_FEM.get(id(prior))
    if prior.fem and (made is None or made[0]() is not prior or made[1] != prior.fem):
        raise ValueError("FEM rates must come from bounds_with_fem, not be handed over")
    return prior


# ---------------------------------------------------------------- FEM reference bank

def slowest_significant(model, *, fraction=0.01):
    """Slowest rate at which the cumulative trace amplitude reaches `fraction`."""
    tr = np.trace(model.C, axis1=1, axis2=2)
    o = np.argsort(model.zeta)
    cum = np.cumsum(np.maximum(tr[o], 0))
    if cum[-1] <= 0:
        raise ValueError("model carries no relaxation amplitude")
    return float(model.zeta[o][int(np.searchsorted(cum/cum[-1], fraction))])


def mesh_outer_radius(path):
    """Radius of an enclosing sphere of the conducting nodes of a Netgen .vol mesh, in
    units of alpha. `path` is a .vol file or a zip that contains one.

    Every domain except the first-named air is treated as conductor. Nodes of curved
    boundaries lie on the true surface; 0.5 percent is added for element curvature.
    """
    p = Path(path)
    if p.suffix == ".zip":
        with zipfile.ZipFile(p) as z:
            names = [i for i in z.infolist() if i.filename.endswith(".vol")]
            if len(names) != 1 or names[0].file_size > 200_000_000:
                raise ValueError("exactly one bounded mesh expected")
            text = io.TextIOWrapper(z.open(names[0]), encoding="utf8", errors="replace").read()
    else:
        text = p.read_text(errors="replace")
    lines = iter(text.splitlines())
    domain_nodes, names, points = {}, {}, None
    for line in lines:
        key = line.strip()
        if key == "volumeelements":
            for _ in range(int(next(lines))):
                f = next(lines).split()
                n = int(f[1])
                domain_nodes.setdefault(int(f[0]), set()).update(int(v) for v in f[2:2+n])
        elif key == "materials":
            for _ in range(int(next(lines))):
                f = next(lines).split()
                names[int(f[0])] = f[1]
        elif key == "points":
            points = np.array([[float(v) for v in next(lines).split()[:3]] for _ in range(int(next(lines)))])
    if points is None or not domain_nodes or not names:
        raise ValueError("not a readable Netgen mesh")
    metal = [d for d in domain_nodes if names.get(d, "air").lower() != "air"]
    if not metal:
        raise ValueError("mesh has no conducting domain")
    x = points[np.array(sorted(set().union(*(domain_nodes[d] for d in metal))))-1]
    c = (x.max(0)+x.min(0))/2
    for _ in range(2000):                        # Badoiu-Clarkson; any centre is a valid enclosure
        d = np.linalg.norm(x-c, axis=1)
        far = int(np.argmax(d))
        c = c+(x[far]-c)/(_+2)
    return float(np.linalg.norm(x-c, axis=1).max()*1.005)


def fem_mesh_path(root, case):
    """Mesh archive shipped with an MPT-Calculator validation sweep, or None."""
    hits = sorted((Path(root)/"Tests"/"Validation_Standards"/case).glob("*/*/Input_files/*.zip"))
    return hits[0] if len(hits) == 1 else None


def fem_constraints(prior, sweeps, *, outer_radius_alpha=None, fractions=(0.001, 0.01), fit_uncertainty=0.15):
    """Rates of reference objects, scaled to the stated size and conductivity.

    Uses zeta ~ 1/(sigma a^2) at fixed shape and permeability, which is exact in the
    eddy-current regime. A case is used only if its outer radius is known (from its mesh)
    and its permeability lies inside the stated interval. The slowest rate is read off the
    fitted spectrum at two cumulative amplitude fractions; terms below the smaller one are
    not seen. `fit_uncertainty` is the relative uncertainty of that reading.

    The result says what rates similar objects have. It constrains what is plausible and
    orders follow-up measurements. It never excludes anything: an object of another shape
    or permeability can be slower. "qualified" only means that a sweep carries mesh and
    domain evidence.
    """
    if prior.conductivity_s_m is None:
        return {"cases": [], "used": 0, "envelope_rad_s": None, "qualified_envelope_rad_s": None,
                "note": "conductivity not stated: FEM rates cannot be scaled"}
    radii = dict(outer_radius_alpha or {})
    rows = []
    s, a, mu = prior.conductivity_s_m, prior.outer_radius_m, prior.relative_permeability
    for name, q in sweeps.items():
        if not isinstance(q, FEMSweep):
            raise ValueError("FEMSweep required")
        p = q.parameters
        row = {"case": name, "status": "UNUSABLE", "qualified": bool(q.mesh_converged and q.model_domain_valid)}
        rows.append(row)
        if name not in radii:
            row["reason"] = "outer radius of the reference geometry unknown"
            continue
        if not all(mu.low*(1-1e-9) <= m <= mu.high*(1+1e-9) for m in p["mu_r"]):
            row["reason"] = "permeability outside the stated interval"
            continue
        from .unified import from_fem
        model = from_fem(q).model
        low_rate, rate = (slowest_significant(model, fraction=f) for f in fractions)
        ref_r, ref_s = radii[name]*p["alpha_m"], max(p["conductivity_s_m"])
        k = ref_s*ref_r**2
        lo, hi = low_rate*k/(s.high*a.high**2)*(1-fit_uncertainty), rate*k/(s.low*a.low**2)*(1+fit_uncertainty)
        own = sphere_slowest(ref_r, ref_s, max(p["mu_r"]))
        row.update(status="USED", slowest_rad_s=[float(lo), float(hi)], reference_slowest_rad_s=rate,
                   reference_outer_radius_m=float(ref_r), sphere_bound_rad_s=float(own),
                   ratio_to_sphere_bound=float(rate/own), slowest_fit_rad_s=low_rate, respects_physics_bound=bool(low_rate >= own*(1-fit_uncertainty)),
                   eigenframe_leakage=float(eigen_report(q.tensors)["worst_row_leakage"]))
    used = [r for r in rows if r["status"] == "USED"]
    qual = [r for r in used if r["qualified"]]

    def span(x):
        return None if not x else [min(r["slowest_rad_s"][0] for r in x), max(r["slowest_rad_s"][1] for r in x)]
    return {"cases": rows, "used": len(used), "envelope_rad_s": span(used), "qualified_envelope_rad_s": span(qual),
            "fractions": list(fractions), "note": "rates of similar objects; never excludes a slower one"}


# The sweeps behind FEM rates are not part of RateBounds, so the rates cannot be derived again
# from the bounds. Only those made here, unchanged since, are accepted by checked_bounds.
_WITH_FEM = {}


def bounds_with_fem(prior, sweeps, *, outer_radius_alpha=None, **kw):
    """Physics bounds with the FEM rates beside them. The bound itself is unchanged."""
    from dataclasses import replace
    b = replace(rate_bounds(prior), fem=fem_constraints(prior, sweeps, outer_radius_alpha=outer_radius_alpha, **kw))
    _WITH_FEM[id(b)] = (weakref.ref(b), copy.deepcopy(b.fem))
    weakref.finalize(b, _WITH_FEM.pop, id(b), None)
    return b
