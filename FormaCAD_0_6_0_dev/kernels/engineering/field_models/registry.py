"""Equation-matched adapter registry for all 1,000 reconciled registry entries.

`build_adapters()` returns one Adapter per registry row. An Adapter is either
IMPLEMENTED (equation, dimension, variant semantics, boundary conditions,
a `run` callable and a `verify` callable) or BLOCKED with a specific reason.
No adapter is marked verified here: verification evidence is produced by
`evidence.py` and judged by `gate.py`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from kernels.engineering.flow_core.errors import ConfigurationError
from kernels.engineering.flow_core.patterns import Registry

from kernels.engineering.field_models import variants as Vdef
from kernels.engineering.field_models.families_scalar import FAMILIES, lookup

if TYPE_CHECKING:
    from kernels.engineering.field_models.scalar_engine import Family

DATA = Path(__file__).resolve().parents[2] / "data"
REGISTRY_CSV = DATA / "field_models.csv"
# release 1.4 registry extension: models added to close gaps found in client cases (erosion, fouling, acoustics)
EXTENSION_CSV = DATA / "field_models_extension.csv"
DIMENSION = {"line_1d": 1, "plane_2d": 2, "volume_3d": 3, "network": 1}


@dataclass
class Adapter:
    model_id: str
    registry_id: str
    origin: str
    name: str
    equation_family: str
    domain: str
    status: str  # IMPLEMENTED | BLOCKED
    engine: str = ""
    equation: str = ""
    geometry: str = ""
    dimension: int | None = None
    variant: str = ""
    variant_definition: str = ""
    boundary_conditions: tuple = ()
    reason: str = ""
    run: Callable | None = field(default=None, repr=False)
    verify: Callable | None = field(default=None, repr=False)
    meta: dict = field(default_factory=dict)

    def describe(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("run", "verify")}


def records(include_extension: bool = True) -> list[dict[str, str]]:
    """The 1,000 reconciled registry models, followed by the registry extension (if present and requested)."""
    with REGISTRY_CSV.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if include_extension and EXTENSION_CSV.exists():
        with EXTENSION_CSV.open(newline="", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    return rows


# ------------------------------------------------------------------ 800: engine routing
QUANTUM_ENGINES = {
    "schrodinger_free": "schrodinger",
    "schrodinger_potential": "schrodinger",
    "gross_pitaevskii": "schrodinger",
    "density_matrix": "lindblad",
    "tunneling_transport": "tunnelling",
    "wigner_transport": "wigner",
}
OTHER_ENGINES = {"phonon_transport": "cattaneo", "compressible_flow": "euler", "lagrangian_drag": "drag"}
NOT_IMPLEMENTED: dict[str, str] = {}

# wave-3 solvers for families that were blocked in release 1.2 (engine "wave3:<key>", checks pass-through)
WAVE3 = {
    "quantum_hydrodynamics": (
        "qhd",
        "Madelung/Bohm QHD: rho_t + div(rho u) = 0, u_t + (u.grad)u = -grad(V + Q), "
        "Q = -D lap(sqrt rho)/sqrt rho; solved in the equivalent psi form (rho > 0, irrotational)",
        ("dirichlet", "neumann"),
    ),
    "quantum_boltzmann": (
        "qbgk",
        "quantum (Fermi-Dirac) kinetic equation f_t + v.grad f = (F_FD - f)/tau; "
        "Uehling-Uhlenbeck collisions in relaxation-time form with exact discrete moment matching",
        ("periodic_x",),
    ),
    "thermoelastic": (
        "thermoelastic",
        "rho u_tt = mu lap u + (lam+mu) grad div u - gamma grad T; "
        "c T_t = div(k grad T) - gamma T0 div u_t (coupled Biot thermoelasticity)",
        ("dirichlet", "periodic", "traction_free"),
    ),
}
WAVE3_NOT_APPLICABLE = {
    ("quantum_boltzmann", "network"): "phase space (x, v) on a graph is undefined",
}


def _scalar_bcs(fam: "Family") -> tuple[str, ...]:
    kinds = sorted(set(fam.bc.values())) + ["neumann"]
    return tuple(sorted(set(kinds)))


@dataclass(frozen=True)
class AdapterRequest:
    """One generated-800 registry row, parsed (domain.family.variant.geometry)."""

    rec: dict
    domain: str
    family: str
    variant: str
    geometry: str

    @classmethod
    def parse(cls, rec: dict) -> "AdapterRequest":
        parts = rec["source_model_id"].split(".")
        if len(parts) != 4:
            raise ConfigurationError("malformed generated model id", context={"id": rec["source_model_id"]})
        domain, family, variant, geometry = parts
        if geometry not in DIMENSION:
            raise ConfigurationError("unknown geometry", context={"id": rec["source_model_id"]})
        if variant not in Vdef.DEFINITIONS:
            raise ConfigurationError("unknown variant", context={"id": rec["source_model_id"]})
        return cls(rec, domain, family, variant, geometry)

    def base(self, **override: object) -> dict:
        r = self.rec
        b = dict(
            model_id=r["source_model_id"],
            registry_id=r["registry_id"],
            origin=r["source"],
            name=r["name"],
            equation_family=r["equation_family"],
            domain=r["domain"],
            geometry=self.geometry,
            dimension=DIMENSION[self.geometry],
            variant=self.variant,
            variant_definition=Vdef.DEFINITIONS[self.variant],
        )
        b.update(override)
        return b


AdapterFactory = Callable[[AdapterRequest], Adapter]
# Factory registry (Open/Closed): a new engine registers a factory; _adapter_800 never changes.
ENGINE_FACTORIES: Registry[AdapterFactory] = Registry("engine factory")
BOX = ("plane_2d", "volume_3d")


def _scalar_family(req: AdapterRequest) -> "Family | None":
    if req.family == "slip_flow" and req.geometry == "network":
        return FAMILIES["slip_flow.network"]
    return lookup(req.domain, req.family)


def route(req: AdapterRequest) -> str:
    """Strategy selection: which engine factory builds this model."""
    if req.family in NOT_IMPLEMENTED:
        return "not_implemented"
    if req.family in WAVE3:
        return "wave3"
    if req.family == "incompressible_flow" and req.geometry in BOX:
        return "ns_wall" if req.variant in ("linear", "temperature_dependent") else "ns_spectral"
    if _scalar_family(req) is not None:
        return "scalar_fv"
    return QUANTUM_ENGINES.get(req.family) or OTHER_ENGINES.get(req.family) or "unsupported"


def _adapter_800(rec: dict) -> Adapter:
    req = AdapterRequest.parse(rec)
    return ENGINE_FACTORIES.get(route(req))(req)


@ENGINE_FACTORIES.register("not_implemented")
def _make_not_implemented(req: AdapterRequest) -> Adapter:
    return Adapter(status="BLOCKED", reason="NOT_IMPLEMENTED: " + NOT_IMPLEMENTED[req.family], **req.base())


@ENGINE_FACTORIES.register("unsupported")
def _make_unsupported(req: AdapterRequest) -> Adapter:
    return Adapter(status="BLOCKED", reason="NOT_IMPLEMENTED: no solver for family " + req.family, **req.base())


@ENGINE_FACTORIES.register("wave3")
def _make_wave3(req: AdapterRequest) -> Adapter:
    key, eq, bcs = WAVE3[req.family]
    if (req.family, req.geometry) in WAVE3_NOT_APPLICABLE:
        return Adapter(
            status="BLOCKED",
            engine="wave3:" + key,
            reason="NOT_APPLICABLE: " + WAVE3_NOT_APPLICABLE[(req.family, req.geometry)],
            **req.base(),
        )
    from kernels.engineering.field_models import wave3_physics as W3

    fn = {"qhd": W3.qhd_verify, "qbgk": W3.qboltzmann_verify, "thermoelastic": W3.thermoelastic_verify}[key]
    g, v = req.geometry, req.variant
    return Adapter(
        status="IMPLEMENTED",
        engine="wave3:" + key,
        equation=eq,
        boundary_conditions=bcs,
        verify=lambda f=fn, g=g, v=v: f(g, v),
        run=lambda f=fn, g=g, v=v: f(g, v),
        **req.base(),
    )


@ENGINE_FACTORIES.register("ns_wall")
def _make_ns_wall(req: AdapterRequest) -> Adapter:
    from kernels.engineering.field_models.wave3_physics import ns_wall_verify

    g, v = req.geometry, req.variant
    return Adapter(
        status="IMPLEMENTED",
        engine="wave3:ns_mac_wall",
        equation="du/dt + div(u u) = -grad p + div(nu(x)(grad u + grad u^T)), div u = 0 "
        "(no-slip box, MAC grid, Chorin projection); nu(x) follows the variant law",
        boundary_conditions=("no_slip",),
        verify=lambda g=g, v=v: ns_wall_verify(g, v),
        run=lambda g=g, v=v: ns_wall_verify(g, v),
        **req.base(),
    )


@ENGINE_FACTORIES.register("ns_spectral")
def _make_ns_spectral(req: AdapterRequest) -> Adapter:
    from kernels.engineering.field_models.flow_engine import SpectralNS, ns_verify

    g, v, d = req.geometry, req.variant, DIMENSION[req.geometry]
    return Adapter(
        status="IMPLEMENTED",
        engine="ns_spectral",
        equation="du/dt + (u.grad)u = -grad p + div(2 nu S), div u = 0 (periodic, pseudo-spectral projection)",
        boundary_conditions=("periodic",),
        run=lambda n=32, T=0.5, dt=0.01, p=None, d=d, v=v: (lambda s: s.run(s.initial()[0], T, dt))(
            SpectralNS(d, n, v, p)
        ),
        verify=lambda g=g, v=v: ns_verify(g, v),
        **req.base(),
    )


@ENGINE_FACTORIES.register("scalar_fv")
def _make_scalar_fv(req: AdapterRequest) -> Adapter:
    fam = _scalar_family(req)
    g, v = req.geometry, req.variant
    ok, why = fam.defined(g, v)
    if not ok:
        return Adapter(status="BLOCKED", engine="scalar_fv", reason="NOT_APPLICABLE: " + why, **req.base())
    from kernels.engineering.field_models.mesh import build, default_levels
    from kernels.engineering.field_models.scalar_engine import Problem, conservation_study, exact_for, mms_study

    def run(
        n: int | None = None, T: float = 0.05, p: dict | None = None, fam: "Family" = fam, g: str = g, v: str = v
    ) -> dict:
        m = build(g, n or default_levels(g)[1])
        ue = exact_for(m, fam.nc, fam)
        pr = Problem(fam, m, v, p, exact=ue, bc_override={"lo0": "neumann", "hi0": "neumann", "lateral": "neumann"})
        r = pr.run(ue(m.X, 0.0), T)
        r["mesh"] = m
        return r

    def verify(fam: "Family" = fam, g: str = g, v: str = v) -> dict:
        return {"mms": mms_study(fam, g, v), "conservation": conservation_study(fam, g, v)}

    return Adapter(
        status="IMPLEMENTED",
        engine="scalar_fv",
        equation=fam.equation,
        boundary_conditions=_scalar_bcs(fam),
        run=run,
        verify=verify,
        meta={"fields": fam.fields, "closure": fam.closure},
        **req.base(),
    )


@ENGINE_FACTORIES.register("schrodinger")
def _make_schrodinger(req: AdapterRequest) -> Adapter:
    from kernels.engineering.field_models.quantum_engine import (
        SCHRODINGER,
        schrodinger_analytic,
        schrodinger_conservation,
        schrodinger_mms,
    )

    f, g, v = req.family, req.geometry, req.variant
    return Adapter(
        status="IMPLEMENTED",
        engine="schrodinger",
        equation=SCHRODINGER[f]["equation"] + "; D = hbar^2/(2m) follows the variant law",
        boundary_conditions=("dirichlet", "neumann"),
        verify=lambda f=f, g=g, v=v: {
            "mms": schrodinger_mms(f, g, v),
            "conservation": schrodinger_conservation(f, g, v),
            "analytic": schrodinger_analytic(f, g) if v == "constant" else None,
        },
        run=lambda f=f, g=g, v=v, **kw: schrodinger_conservation(f, g, v, **kw),
        **req.base(),
    )


@ENGINE_FACTORIES.register("lindblad")
def _make_lindblad(req: AdapterRequest) -> Adapter:
    from kernels.engineering.field_models.quantum_engine import lindblad_verify

    g, v = req.geometry, req.variant
    return Adapter(
        status="IMPLEMENTED",
        engine="lindblad",
        equation="d rho/dt = -i [H, rho] + gamma (diag(rho) - rho), "
        "H = mesh hopping Hamiltonian (D follows the variant law)",
        boundary_conditions=("neumann",),
        verify=lambda g=g, v=v: lindblad_verify(g, v),
        run=lambda g=g, v=v: lindblad_verify(g, v),
        **req.base(),
    )


@ENGINE_FACTORIES.register("tunnelling")
def _make_tunnelling(req: AdapterRequest) -> Adapter:
    from kernels.engineering.field_models.quantum_engine import tunnelling, tunnelling_verify

    defs = {
        "constant": "rectangular barrier",
        "linear": "biased (trapezoidal) barrier",
        "nonlinear": "parabolic barrier",
        "temperature_dependent": "Fermi-window thermal average of T(E)",
        "stochastic": "seeded random barrier profile",
    }
    geo_eq = {
        "line_1d": "1D transfer matrix",
        "plane_2d": "2D waveguide: sum over transverse modes",
        "volume_3d": "3D waveguide: sum over transverse modes",
        "network": "barrier + degree-3 Kirchhoff star junction (equivalent 2k impedance)",
    }
    g, v = req.geometry, req.variant
    return Adapter(
        status="IMPLEMENTED",
        engine="tunnelling",
        equation="-D psi'' + V(x) psi = E psi, scattering states; " + geo_eq[g],
        boundary_conditions=("scattering",),
        verify=lambda g=g, v=v: tunnelling_verify(g, v),
        run=lambda g=g, v=v, **kw: tunnelling(g, v, **kw),
        **req.base(variant_definition=defs[v]),
    )


@ENGINE_FACTORIES.register("wigner")
def _make_wigner(req: AdapterRequest) -> Adapter:
    if req.geometry == "network":
        return Adapter(
            status="BLOCKED",
            engine="wigner",
            reason="NOT_APPLICABLE: phase space on a graph is undefined",
            **req.base(),
        )
    from kernels.engineering.field_models.quantum_engine import wigner_verify

    defs = {
        "constant": "free streaming",
        "linear": "uniform force",
        "nonlinear": "cosine lattice potential (full nonlocal Wigner term)",
        "temperature_dependent": "BGK relaxation to Maxwellian at kT",
        "stochastic": "seeded random periodic potential",
    }
    g, v = req.geometry, req.variant
    return Adapter(
        status="IMPLEMENTED",
        engine="wigner",
        equation="f_t + (p/m).grad_x f + Theta[V] f = 0 (Wigner-Moyal, exact split-step)",
        boundary_conditions=("periodic_x",),
        verify=lambda g=g, v=v: wigner_verify(g, v),
        run=lambda g=g, v=v: wigner_verify(g, v),
        **req.base(variant_definition=defs[v]),
    )


@ENGINE_FACTORIES.register("cattaneo")
def _make_cattaneo(req: AdapterRequest) -> Adapter:
    from kernels.engineering.field_models.hyperbolic_engine import cattaneo_verify

    g, v = req.geometry, req.variant
    return Adapter(
        status="IMPLEMENTED",
        engine="cattaneo",
        equation="C dT/dt + div q = 0, tau dq/dt + q = -k grad T (Cattaneo-Vernotte)",
        boundary_conditions=("neumann",),
        verify=lambda g=g, v=v: cattaneo_verify(g, v),
        run=lambda g=g, v=v: cattaneo_verify(g, v),
        **req.base(),
    )


@ENGINE_FACTORIES.register("euler")
def _make_euler(req: AdapterRequest) -> Adapter:
    from kernels.engineering.field_models.hyperbolic_engine import EOS, euler_verify

    g, v = req.geometry, req.variant
    if g == "network":
        from kernels.engineering.field_models.wave3_physics import euler_network_verify

        return Adapter(
            status="IMPLEMENTED",
            engine="wave3:euler_network",
            equation="dU/dt + dF(U)/ds = 0 on each pipe (HLLC); 0D junction plenum "
            "V_J dU_J/dt = sum of pipe-mouth fluxes (mass, energy, species)",
            boundary_conditions=("junction_plenum", "reflective_wall"),
            verify=lambda v=v: euler_network_verify(v),
            run=lambda v=v: euler_network_verify(v),
            **req.base(variant_definition=EOS[v]),
        )
    if v not in EOS:
        return Adapter(
            status="BLOCKED", engine="euler", reason=f"NOT_IMPLEMENTED: {v} EOS variant not implemented", **req.base()
        )
    return Adapter(
        status="IMPLEMENTED",
        engine="euler",
        equation="dU/dt + div F(U) = 0, U = (rho, rho u, E), HLLC",
        boundary_conditions=("periodic", "transmissive"),
        verify=lambda g=g, v=v: euler_verify(g, v),
        run=lambda g=g, v=v: euler_verify(g, v),
        **req.base(variant_definition=EOS[v]),
    )


@ENGINE_FACTORIES.register("drag")
def _make_drag(req: AdapterRequest) -> Adapter:
    if req.geometry == "network":
        return Adapter(
            status="BLOCKED",
            engine="drag",
            reason="NOT_APPLICABLE: free particle trajectories are not constrained to a graph",
            **req.base(),
        )
    from kernels.engineering.field_models.flow_engine import drag_verify

    defs = {
        "constant": "Stokes relaxation time",
        "linear": "tau varies linearly in space",
        "nonlinear": "Schiller-Naumann Re_p correction",
        "temperature_dependent": "Sutherland viscosity at local T",
        "stochastic": "seeded random tau field",
    }
    g, v = req.geometry, req.variant
    return Adapter(
        status="IMPLEMENTED",
        engine="drag",
        equation="dx/dt = v, dv/dt = (u_f(x) - v)/tau_p(Re_p, T, x)",
        boundary_conditions=("free_space",),
        verify=lambda g=g, v=v: drag_verify(g, v),
        run=lambda g=g, v=v: drag_verify(g, v),
        **req.base(variant_definition=defs[v]),
    )


# ------------------------------------------------------------------ 200
BLOCK_200 = {
    "RANS one-equation": "requires curvature/rotation or QCR extensions in a 2D/3D mean-flow solver",
    "RANS k-ε family": "high-Re k-epsilon forms need wall functions in a 2D/3D solver; low-Re variants "
    "implemented separately",
    "RANS k-ω family": "variant extensions (sustaining, curvature, TNT) need 2D/3D mean-flow solver",
    "Elliptic-relaxation and multi-equation RANS": "elliptic relaxation (v2-f, zeta-f) not implemented",
    "Explicit algebraic and nonlinear stress models": "anisotropic stress closures need a 2D/3D solver",
    "Reynolds-stress models": "seven-equation RSM not implemented",
    "Hybrid RANS-LES": "requires 3D unsteady turbulent solver and reference DNS/experiment",
    "LES sub-grid-scale models": "requires 3D unsteady turbulent solver and reference DNS",
    "Near-wall treatment": "non-equilibrium / two-layer forms need pressure-gradient coupled solver",
    "Laminar–turbulent transition": "transition transport/stability solvers not implemented",
    "Multiphase interface capturing and tracking": "interface capturing schemes not implemented",
    "Multiphase dispersed-flow frameworks": "Euler-Euler / DPM / DEM / PBM frameworks not implemented",
    "Cavitation, boiling and phase change": "mass-transfer models need a multiphase solver",
    "Spray and droplet models": "spray breakup/collision require Lagrangian spray solver",
    "Combustion": "flamelet/PDF/TFLES/EDC tabulation not implemented",
    "Pollutant and soot": "pollutant/soot kinetics require validated rate data not supplied",
    "Radiation": "DTRM / WSGG coefficients not implemented",
    "Heat transfer and buoyancy": "requires coupled buoyant flow solver",
    "Compressibility and thermophysical properties": "not implemented",
    "Porous media, rotating machinery and source models": "rotating/moving-mesh methods need a 2D/3D unsteady solver",
    "Pressure–velocity coupling": "segregated SIMPLE-family coupling needs a staggered 2D solver "
    "(not implemented); projection is implemented as CFD-NP-06",
    "Standalone solvers and alternative methods": "not implemented",
    "Reduced-order models and surrogates": "neural-network surrogates need training data and a "
    "deep-learning stack not available offline",
}


def _adapter_200(rec: dict) -> Adapter:
    from kernels.engineering.field_models.original_models import ORIGINAL

    base = dict(
        model_id=rec["source_model_id"],
        registry_id=rec["registry_id"],
        origin=rec["source"],
        name=rec["name"],
        equation_family=rec["equation_family"],
        domain=rec["domain"],
    )
    if rec["source_model_id"] in ORIGINAL:
        key, desc, fn = ORIGINAL[rec["source_model_id"]]
        geom = "channel_1d" if rec["equation_family"].startswith("RANS") else "canonical"
        return Adapter(
            status="IMPLEMENTED",
            engine="original:" + key,
            equation=desc,
            geometry=geom,
            dimension=1 if geom == "channel_1d" else None,
            variant="as_published",
            variant_definition="model as named in the registry",
            boundary_conditions=("canonical_problem",),
            verify=fn,
            run=fn,
            **base,
        )
    from kernels.engineering.field_models.wave2_evidence import SCOPE_LIMITED, all_models

    w2 = all_models()
    if rec["source_model_id"] in w2:
        mod, key, desc, fn = w2[rec["source_model_id"]]
        return Adapter(
            status="IMPLEMENTED",
            engine=f"wave2:{mod}.{key}",
            equation=desc,
            geometry="canonical",
            variant="as_published",
            variant_definition="model as named in the registry",
            boundary_conditions=("canonical_problem",),
            verify=fn,
            run=fn,
            meta={"scope_limitation": SCOPE_LIMITED.get(rec["source_model_id"], "")},
            **base,
        )
    return Adapter(
        status="BLOCKED", reason="NOT_IMPLEMENTED: " + BLOCK_200.get(rec["equation_family"], "no solver"), **base
    )


def build_adapters() -> list[Adapter]:
    out = []
    for r in records():
        out.append(_adapter_800(r) if r["source"] == "additional_800" else _adapter_200(r))
    return out


def summary(adapters: list[Adapter] | None = None) -> dict[str, int]:
    adapters = adapters or build_adapters()
    from collections import Counter

    c = Counter((a.origin, a.status) for a in adapters)
    return {f"{o}:{s}": n for (o, s), n in sorted(c.items())}
