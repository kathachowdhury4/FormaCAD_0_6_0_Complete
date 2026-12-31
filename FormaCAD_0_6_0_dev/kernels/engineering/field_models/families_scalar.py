"""Governing-equation definitions for the registry families solved by the
conservative scalar/multi-component engine.

Each Family records the equation in words, the field(s), the physical closure
that produces the base coefficient, any family-intrinsic nonlinearity, the
boundary conditions the adapter supports, and the geometries for which the
equation is physically defined. Solver inputs are dimensionless; the closure
functions below convert physical inputs to the dimensionless coefficients and
are tested separately against their formulas.
"""

from __future__ import annotations

import math

import numpy as np

from kernels.engineering.field_models.scalar_engine import Family

KB = 1.380649e-23
R_GAS = 8.314462618

BOX = ("line_1d", "plane_2d", "volume_3d")
ALL = BOX + ("network",)


# ---------------------------------------------------------------- closures
def stokes_einstein(T, mu, radius):
    """D = kB T / (6 pi mu a)."""
    return KB * T / (6 * math.pi * mu * radius)


def knudsen_diffusivity(pore_diameter, T, molar_mass):
    """D_K = (d/3) sqrt(8 R T / (pi M))."""
    return pore_diameter / 3.0 * math.sqrt(8 * R_GAS * T / (math.pi * molar_mass))


def bosanquet(D_molecular, D_knudsen):
    return 1.0 / (1.0 / D_molecular + 1.0 / D_knudsen)


def maxwell_nanofluid(k_f, k_p, phi):
    """Maxwell effective conductivity of a dilute suspension of spheres."""
    return k_f * (k_p + 2 * k_f + 2 * phi * (k_p - k_f)) / (k_p + 2 * k_f - phi * (k_p - k_f))


def porous_effective(eps, k_f, k_s):
    """Parallel (arithmetic) bound for local-thermal-equilibrium porous conduction."""
    return eps * k_f + (1 - eps) * k_s


def settling_velocity(rho_p, rho_f, d, mu, g=9.81):
    return (rho_p - rho_f) * g * d * d / (18 * mu)


def effective_diffusivity(D_m, porosity, tortuosity):
    return D_m * porosity / tortuosity


# ---------------------------------------------------------------- reactions
def r_joule(U, X, p):
    return np.full_like(U, p["sigma_e"] * p["E"] ** 2)


def r_two_temperature(U, X, p):
    G = p["G"]
    return np.array([-G * (U[0] - U[1]), G * (U[0] - U[1])])


def r_drag_exchange(U, X, p):
    beta = p["beta_drag"]
    return np.array([beta * (U[1] - U[0]), beta * (U[0] - U[1])])


def r_haff(U, X, p):
    return -p["gamma"] * np.abs(U) ** 1.5


def r_tke(U, X, p):
    return -p["C_D"] * np.abs(U) ** 1.5 / p["ell"]


def r_arrhenius(U, X, p):
    Y, T = U
    w = p["A"] * Y * np.exp(-p["Ta"] / np.maximum(T, 1e-6))
    return np.array([-w, p["Q"] * w])


def r_coagulation(U, X, p):
    """Smoluchowski, constant kernel K, in mass units m_k = k N_k (k = 1..K)."""
    K = U.shape[0]
    k = np.arange(1, K + 1)[:, None]
    N = U / k
    out = np.zeros_like(U)
    tot = N.sum(axis=0)
    for i in range(K):
        gain = 0.5 * sum(N[j] * N[i - 1 - j] for j in range(i)) if i else 0.0
        out[i] = (i + 1) * p["Kc"] * (gain - N[i] * tot)
    return out


# ---------------------------------------------------------------- intrinsic laws
def i_power(n, offset=0.0, key=None):
    def g(c, u, X, p):
        b = p.get(key, offset) if key else offset
        return np.abs(u) ** n + b

    return g


def i_ito(c, u, X, p):  # placeholder; Ito drift handled in drift()
    return np.ones_like(u)


def smooth_enthalpy(eps=0.1, Tm=1.0, latent=0.5):
    """T(H) with latent heat L released over a smoothed mushy band of width eps."""

    def T_of_H(H):
        # H = T + L * s((T - Tm)/eps), s smooth step; invert monotone map by Newton
        T = np.array(H, float) - 0.5 * latent
        for _ in range(30):
            z = (T - Tm) / eps
            s = 0.5 * (1 + np.tanh(z))
            ds = 0.5 / np.cosh(np.clip(z, -50, 50)) ** 2 / eps
            T = T - (T + latent * s - H) / (1 + latent * ds)
        return T

    return T_of_H


def ito_drift(variant_coeff):
    """Ito Fokker-Planck flux -grad(D p) = -D grad p - p grad D: velocity -grad D(x)."""
    from kernels.engineering.field_models import variants as V

    def drift(X, axis, dim, variant, p):
        if variant in ("constant", "nonlinear"):
            return np.zeros(X.shape[0])
        h = 1e-4
        Y1 = X.copy()
        Y1[:, axis] += h
        Y0 = X.copy()
        Y0[:, axis] -= h
        one = np.ones(X.shape[0])
        g1 = V.multiplier(variant, one, Y1, dim, False, p)
        g0 = V.multiplier(variant, one, Y0, dim, False, p)
        return -p.get("D0", 0.1) * (g1 - g0) / (2 * h) if axis < dim else np.zeros(X.shape[0])

    return drift


def kynch(u):
    return u * (1 - u)


# ---------------------------------------------------------------- families
def _f(**kw):
    return Family(**kw)


FAMILIES = {
    # ------------------------------------------------ solid state
    "fourier_conduction": _f(
        name="fourier_conduction",
        domain="solid_state",
        fields=("T",),
        thermal=True,
        equation="rho c_p dT/dt = div(k grad T)",
        D0=(0.1,),
        closure="k, rho c_p supplied; D = k/(rho c_p)",
    ),
    "anisotropic_conduction": _f(
        name="anisotropic_conduction",
        domain="solid_state",
        fields=("T",),
        thermal=True,
        equation="rho c_p dT/dt = div(K grad T), K = k diag(1, 0.5, 0.25) (principal axes)",
        D0=(0.12,),
        anisotropy=(1.0, 0.5, 0.25),
        geometries=("plane_2d", "volume_3d"),
        closure="principal conductivities k_x, k_y, k_z",
    ),
    "electron_heat": _f(
        name="electron_heat",
        domain="solid_state",
        fields=("T_e", "T_l"),
        thermal=True,
        equation="C_e dTe/dt = div(k_e grad Te) - G (Te - Tl); C_l dTl/dt = G (Te - Tl) "
        "(two-temperature model, lattice conduction neglected)",
        capacity=(1.0, 3.0),
        D0=(0.1, 0.0),
        reaction=r_two_temperature,
        params={"G": 2.0},
        reaction_rate=2.0,
        closure="Anisimov two-temperature model; G electron-phonon coupling",
    ),
    "porous_solid_heat": _f(
        name="porous_solid_heat",
        domain="solid_state",
        fields=("T",),
        thermal=True,
        equation="(rho c)_eff dT/dt + (rho c)_f u.grad T = div(k_eff grad T), "
        "k_eff = eps k_f + (1-eps) k_s (local thermal equilibrium)",
        capacity=(1.5,),
        D0=(porous_effective(0.4, 0.05, 0.2),),
        advection=0.3,
        closure="porous_effective(eps, k_f, k_s)",
    ),
    "joule_heating": _f(
        name="joule_heating",
        domain="solid_state",
        fields=("T",),
        thermal=True,
        equation="rho c_p dT/dt = div(k grad T) + sigma_e |E|^2 (uniform field, Ohmic source)",
        D0=(0.1,),
        reaction=r_joule,
        params={"sigma_e": 1.0, "E": 0.5},
        closure="sigma_e electrical conductivity, E applied field",
    ),
    "phase_change": _f(
        name="phase_change",
        domain="solid_state",
        fields=("H",),
        thermal=False,
        equation="dH/dt = div(k grad T(H)), H = c T + L s((T - Tm)/eps) (enthalpy method, smoothed mushy zone)",
        D0=(0.1,),
        potential=smooth_enthalpy(),
        params={},
        closure="latent heat L, melting temperature Tm, mushy width eps",
    ),
    # ------------------------------------------------ nanoscale
    "effective_diffusion": _f(
        name="effective_diffusion",
        domain="nanoscale",
        fields=("c",),
        equation="dc/dt = div(D_eff grad c), D_eff = D_m eps / tau",
        D0=(effective_diffusivity(0.25, 0.4, 1.0),),
        closure="effective_diffusivity(D_m, eps, tau)",
    ),
    "knudsen_transport": _f(
        name="knudsen_transport",
        domain="nanoscale",
        fields=("c",),
        equation="dc/dt = div(D grad c), 1/D = 1/D_m + 1/D_K (Bosanquet), D_K = (d/3) sqrt(8RT/(pi M))",
        D0=(bosanquet(0.2, 0.2),),
        closure="bosanquet(D_m, knudsen_diffusivity(d, T, M))",
    ),
    "slip_flow": _f(
        name="slip_flow",
        domain="nanoscale",
        fields=("u",),
        equation="rho du/dt = div(mu grad u) + G (unidirectional channel/duct flow), "
        "Navier slip -mu du/dn = (mu/b) u on walls",
        D0=(0.1,),
        reaction=lambda U, X, p: np.full_like(U, p["G"]),
        params={"G": 1.0},
        robin=1.0,
        geometries=("line_1d", "plane_2d"),
        bc={"lo0": "robin", "hi0": "robin", "lateral": "robin"},
        closure="slip length b: robin coefficient = mu / b",
    ),
    "nanofluid_heat": _f(
        name="nanofluid_heat",
        domain="nanoscale",
        fields=("T",),
        thermal=True,
        equation="(rho c)_nf dT/dt + (rho c)_nf u.grad T = div(k_nf grad T), Maxwell k_nf",
        capacity=(1.0,),
        D0=(maxwell_nanofluid(0.1, 4.0, 0.05),),
        advection=0.4,
        closure="maxwell_nanofluid(k_f, k_p, phi)",
    ),
    "brownian_transport": _f(
        name="brownian_transport",
        domain="nanoscale",
        fields=("c",),
        equation="dc/dt + div(v_s c) = div(D_SE grad c), D_SE = kB T/(6 pi mu a)",
        D0=(0.08,),
        advection=0.3,
        closure="stokes_einstein(T, mu, a); settling_velocity",
    ),
    "surface_reaction": _f(
        name="surface_reaction",
        domain="nanoscale",
        fields=("c",),
        equation="dc/dt = div(D grad c) in bulk; reactive wall -D dc/dn = k_s c (first-order "
        "heterogeneous reaction, Robin)",
        D0=(0.1,),
        robin=0.5,
        bc={"lo0": "dirichlet", "hi0": "robin", "lateral": "dirichlet"},
        closure="k_s surface rate constant",
    ),
    "thin_film_flow": _f(
        name="thin_film_flow",
        domain="nanoscale",
        fields=("h",),
        equation="dh/dt = div((rho g h^3 / (3 mu)) grad h) (gravity-driven lubrication; surface tension neglected)",
        D0=(0.1,),
        intrinsic=lambda c, u, X, p: np.abs(u) ** 3,
        closure="rho g / (3 mu)",
    ),
    "nanoporous_flow": _f(
        name="nanoporous_flow",
        domain="nanoscale",
        fields=("p",),
        equation="phi dp/dt = div((k/mu) (p + b) grad p) (isothermal gas, Klinkenberg slip b)",
        D0=(0.1,),
        intrinsic=lambda c, u, X, p: np.abs(u) + p.get("b_klink", 0.3),
        params={"b_klink": 0.3},
        closure="k permeability, b Klinkenberg coefficient",
    ),
    # ------------------------------------------------ particle
    "particle.advection_diffusion": _f(
        name="advection_diffusion",
        domain="particle",
        fields=("c",),
        equation="dc/dt + div(a c) = div(D grad c)",
        D0=(0.1,),
        advection=0.5,
    ),
    "brownian_motion": _f(
        name="brownian_motion",
        domain="particle",
        fields=("p",),
        equation="dp/dt = laplacian(D p) (Ito Fokker-Planck for dX = sqrt(2D) dW; drift -grad D for heterogeneous D)",
        D0=(0.1,),
        params={"D0": 0.1, "_drift_max": 0.2},
        drift=ito_drift(None),
        exclude={
            ("network", v): "Ito drift -grad D(x) at a graph vertex needs a vertex "
            "condition (Feller/Walsh) not specified by the registry"
            for v in ("linear", "temperature_dependent", "stochastic")
        },
        closure="D from stokes_einstein",
    ),
    "deposition": _f(
        name="deposition",
        domain="particle",
        fields=("c",),
        equation="dc/dt + div(a c) = div(D grad c); collecting wall -D dc/dn = v_d c",
        D0=(0.1,),
        advection=0.3,
        robin=0.8,
        bc={"lo0": "dirichlet", "hi0": "robin", "lateral": "dirichlet"},
        closure="v_d deposition velocity",
    ),
    "aggregation": _f(
        name="aggregation",
        domain="particle",
        fields=tuple(f"m{k}" for k in range(1, 9)),
        equation="dm_k/dt = div(D_k grad m_k) + k [ (K/2) sum_{i+j=k} N_i N_j - K N_k sum N ] "
        "(Smoluchowski, constant kernel, m_k = k N_k, truncated at K=8)",
        D0=tuple(0.1 / k ** (1 / 3) for k in range(1, 9)),
        reaction=r_coagulation,
        params={"Kc": 1.0},
        variant_components=tuple(range(8)),
        reaction_rate=25.0,
        closure="D_k = D_1 k^(-1/3) (Stokes-Einstein of fractal-free spheres)",
    ),
    "erosion": _f(
        name="erosion",
        domain="particle",
        fields=("z_b",),
        equation="(1 - lambda_p) dz/dt = div(K_s grad z) (Exner with slope-driven Culling transport q = -K_s grad z)",
        capacity=(0.6,),
        D0=(0.06,),
        closure="K_s transport coefficient, lambda_p porosity",
    ),
    "two_way_coupling": _f(
        name="two_way_coupling",
        domain="particle",
        fields=("u_f", "u_p"),
        equation="rho_f du_f/dt = div(mu grad u_f) + beta (u_p - u_f); rho_p a_p du_p/dt = beta (u_f - u_p)",
        capacity=(1.0, 2.0),
        D0=(0.1, 0.0),
        reaction=r_drag_exchange,
        params={"beta_drag": 3.0},
        reaction_rate=3.0,
        closure="beta = 18 mu alpha_p / d_p^2 (Stokes interphase drag)",
    ),
    "granular_flow": _f(
        name="granular_flow",
        domain="particle",
        fields=("theta",),
        thermal=True,
        equation="(3/2) rho dT/dt = div(kappa(T) grad T) - gamma T^(3/2) "
        "(granular temperature, kinetic theory, kappa ~ sqrt(T), Haff cooling)",
        capacity=(1.5,),
        D0=(0.1,),
        reaction=r_haff,
        params={"gamma": 0.5},
        intrinsic=lambda c, u, X, p: np.sqrt(np.abs(u)),
        closure="kappa0, gamma from restitution coefficient",
    ),
    # ------------------------------------------------ whole system
    "whole_system.advection_diffusion": _f(
        name="advection_diffusion",
        domain="whole_system",
        fields=("phi",),
        equation="dphi/dt + div(a phi) = div(D grad phi)",
        D0=(0.1,),
        advection=0.5,
    ),
    "reacting_flow": _f(
        name="reacting_flow",
        domain="whole_system",
        fields=("Y", "T"),
        equation="dY/dt + div(aY) = div(D grad Y) - w; dT/dt + div(aT) = div(D grad T) + Q w; "
        "w = A Y exp(-Ta/T) (single-step Arrhenius, unit Lewis number)",
        D0=(0.1, 0.1),
        advection=0.3,
        reaction=r_arrhenius,
        params={"A": 2.0, "Ta": 1.0, "Q": 0.5},
        variant_components=(0, 1),
        reaction_rate=2.0,
        closure="A, Ta, Q",
    ),
    "multiphase_flow": _f(
        name="multiphase_flow",
        domain="whole_system",
        fields=("alpha",),
        equation="dalpha/dt + div(v_t alpha (1 - alpha)) = div(D grad alpha) (drift-flux / Kynch, regularised)",
        D0=(0.1,),
        advection=0.4,
        adv_shape=kynch,
        closure="v_t hindered settling velocity",
    ),
    "turbulence_rans": _f(
        name="turbulence_rans",
        domain="whole_system",
        fields=("k",),
        equation="dk/dt = div((nu + ell sqrt(k)) grad k) - C_D k^(3/2)/ell (Prandtl one-equation model, no mean shear)",
        D0=(1.0,),
        reaction=r_tke,
        params={"C_D": 0.08, "ell": 0.2, "nu": 0.05},
        intrinsic=lambda c, u, X, p: p["nu"] + p["ell"] * np.sqrt(np.abs(u)),
        closure="Prandtl-Kolmogorov: nu_t = ell sqrt(k), eps = C_D k^1.5 / ell",
    ),
    "system_network": _f(
        name="system_network",
        domain="whole_system",
        fields=("T",),
        thermal=True,
        equation="C_i dT_i/dt = sum_j G_ij (T_j - T_i) (lumped RC thermal network; "
        "G_ij = k A / d; continuum limit div(k grad T))",
        D0=(0.1,),
        closure="conductances G_ij = k A_f / d_f from mesh geometry",
    ),
}


def conjugate_exact(klo=1.0, khi=0.25):
    """Flux-continuous exact field across the x0 = 1/2 material interface."""

    def make(geometry, nc):
        dim = {"line_1d": 1, "plane_2d": 2, "volume_3d": 3}[geometry]

        def u(X, t):
            x = X[:, 0]
            k = np.where(x < 0.5, klo, khi)
            psi = np.sin(np.pi * (x - 0.5)) / k + 0.3 * np.cos(np.pi * (x - 0.5))
            prod = np.ones(X.shape[0])
            for j in range(1, dim):
                prod *= np.sin(np.pi * X[:, j] + 0.3 * j + 0.4)
            return np.array([1.0 + 0.25 * np.exp(-t) * psi * prod])

        return u

    return make


FAMILIES["conjugate_heat"] = _f(
    name="conjugate_heat",
    domain="whole_system",
    fields=("T",),
    thermal=True,
    equation="rho c dT/dt = div(k_m grad T), k_m = k_solid (x0 < 1/2) | k_fluid (x0 > 1/2); "
    "continuity of T and normal heat flux at the interface (harmonic face conductance)",
    D0=(0.1,),
    piecewise=(1.0, 0.25),
    exact=conjugate_exact(1.0, 0.25),
    geometries=BOX,
    levels={"plane_2d": (16, 32, 64), "volume_3d": (8, 16, 32)},
    closure="k_solid, k_fluid; interface conductance 2 k_s k_f/(k_s + k_f) per unit d",
)

FAMILIES["incompressible_flow.reduced"] = _f(
    name="incompressible_flow",
    domain="whole_system",
    fields=("u",),
    equation="line_1d: rho du/dt = d/dy(mu du/dy) - dp/dx (unidirectional channel, "
    "div u = 0 exactly); network: compliant Hagen-Poiseuille network "
    "C dp_i/dt = sum_j G_ij (p_j - p_i), G = pi R^4/(8 mu L)",
    D0=(0.1,),
    reaction=lambda U, X, p: np.full_like(U, p["G"]),
    params={"G": 1.0},
    geometries=("line_1d", "network"),
    closure="G pressure gradient (1D); conductances from Hagen-Poiseuille (network)",
)


def lookup(domain, family):
    if family == "incompressible_flow":
        return FAMILIES["incompressible_flow.reduced"]
    if family == "advection_diffusion":
        return FAMILIES[f"{domain}.advection_diffusion"]
    return FAMILIES.get(family)


# slip flow on a pipe network: the unidirectional cross-channel equation is not defined on a graph, but the
# network form of slip flow is: Kirchhoff mass balance with slip-corrected Hagen-Poiseuille conductances.
SLIP_B_OVER_R = 0.05
FAMILIES["slip_flow.network"] = _f(
    name="slip_flow",
    domain="nanoscale",
    fields=("p",),
    equation="compliant slip-flow pipe network: C dp/dt = d/ds(G dp/ds), "
    "G = pi R^4/(8 mu) (1 + 4 b/R) (Maxwell first-order slip); Kirchhoff mass balance at junctions",
    D0=(0.1 * (1 + 4 * SLIP_B_OVER_R),),
    geometries=("network",),
    closure="slip length b, pipe radius R: conductance factor (1 + 4 b/R)",
)
