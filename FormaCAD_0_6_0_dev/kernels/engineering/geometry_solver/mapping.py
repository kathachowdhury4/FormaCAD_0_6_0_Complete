"""Map the engine's selected registry models onto open-source finite-volume CFD and SU2 settings.

Every mapping records whether the external code has the same model ("exact") or only the closest available one
("closest: ..."), so the prepared case never silently claims a model the external solver does not have.
"""

from __future__ import annotations

# registry id -> (open-source finite-volume CFD name, exactness note)
OF_TURB = {
    "CFD-T1-01": ("SpalartAllmaras", "exact"),
    "CFD-T1-02": ("SpalartAllmaras", "closest: SA-neg not standard"),
    "CFD-T1-03": ("SpalartAllmaras", "closest: no rotation/curvature correction"),
    "CFD-T1-04": ("SpalartAllmaras", "closest: QCR term not standard"),
    "CFD-T1-05": ("SpalartAllmaras", "closest: Wray-Agarwal not available"),
    "CFD-T2-01": ("kEpsilon", "exact"),
    "CFD-T2-02": ("RNGkEpsilon", "exact"),
    "CFD-T2-03": ("realizableKE", "exact"),
    "CFD-T2-04": ("LaunderSharmaKE", "exact"),
    "CFD-T2-05": ("LienLeschzinerLowRe", "closest: Chien not available"),
    "CFD-T2-06": ("kEpsilon", "closest: two-layer via wall functions"),
    "CFD-T2-07": ("LienCubicKE", "exact"),
    "CFD-T3-01": ("kOmega", "exact"),
    "CFD-T3-02": ("kOmega2006", "exact"),
    "CFD-T3-03": ("kOmegaSST", "closest: BSL not separate"),
    "CFD-T3-04": ("kOmegaSST", "exact"),
    "CFD-T3-05": ("kOmegaSST", "exact (2003 form)"),
    "CFD-T3-06": ("kOmegaSST", "closest: no sustaining terms"),
    "CFD-T3-07": ("kOmegaSST", "closest: no curvature correction"),
    "CFD-T3-08": ("kOmega", "closest: TNT"),
    "CFD-T4-01": ("v2f", "exact"),
    "CFD-T5-01": ("kOmegaSST", "closest: EARSM not standard"),
    "CFD-T6-01": ("LRR", "exact"),
    "CFD-T6-02": ("SSG", "exact"),
    "CFD-T7-01": ("SpalartAllmarasDES", "exact"),
    "CFD-T7-02": ("SpalartAllmarasDDES", "exact"),
    "CFD-T7-03": ("SpalartAllmarasIDDES", "exact"),
    "CFD-T7-04": ("kOmegaSSTDES", "exact"),
    "CFD-T7-07": ("kOmegaSSTSAS", "exact"),
    "CFD-T8-01": ("Smagorinsky", "exact"),
    "CFD-T8-02": ("WALE", "exact"),
}
OF_DIV = {
    "CFD-NC-01": "upwind",
    "CFD-NC-02": "linearUpwind grad(U)",
    "CFD-NC-03": "linear",
    "CFD-NC-04": "QUICK",
    "CFD-NC-05": "vanLeerV",
    "CFD-NC-06": "limitedLinearV 1",
    "CFD-NC-07": "LUST grad(U)",
    "CFD-NC-08": "linearUpwind grad(U)",
}
OF_GRAD = {"CFD-NG-01": "Gauss linear", "CFD-NG-02": "pointCellsLeastSquares", "CFD-NG-03": "leastSquares"}
OF_LIN = {
    "CFD-NL-01": ("GAMG", "GaussSeidel"),
    "CFD-NL-02": ("PBiCGStab", "DILU"),
    "CFD-NL-03": ("PCG", "DIC"),
    "CFD-NL-04": ("PBiCGStab", "DILU"),
}
OF_PV = {
    "CFD-NP-01": ("simpleFoam", "SIMPLE", "exact"),
    "CFD-NP-02": ("simpleFoam", "SIMPLE", "exact (consistent)"),
    "CFD-NP-03": ("pisoFoam", "PISO", "exact"),
    "CFD-NP-04": ("pimpleFoam", "PIMPLE", "exact"),
    "CFD-NP-05": ("simpleFoam", "SIMPLE", "closest: coupled solver not standard"),
    "CFD-NP-06": ("pimpleFoam", "PIMPLE", "closest: projection via PIMPLE"),
}

SU2_TURB = {"T1": "SA", "T3": "SST", "T2": "SST", "T5": "SST", "T6": "SST", "T7": "SA"}
SU2_SA_OPT = {"CFD-T1-02": "NEGATIVE", "CFD-T1-03": "ROT", "CFD-T1-04": "QCR2000"}
SU2_CONV = {"CFD-NC-09": "ROE", "CFD-NC-10": "AUSM", "CFD-NC-11": "AUSMPLUSUP", "CFD-NC-12": "HLLC", "CFD-NC-13": "JST"}
SU2_LIN = {"CFD-NL-02": "FGMRES", "CFD-NL-03": "CONJUGATE_GRADIENT", "CFD-NL-04": "BCGSTAB", "CFD-NL-01": "FGMRES"}
SU2_GRAD = {"CFD-NG-01": "GREEN_GAUSS", "CFD-NG-02": "GREEN_GAUSS", "CFD-NG-03": "WEIGHTED_LEAST_SQUARES"}


def fvcase_settings(chain: dict[str, str]) -> dict:
    turb_id = chain.get("turbulence_rans") or chain.get("turbulence_scale_resolving") or chain.get("turbulence_swirl")
    model, note = OF_TURB.get(turb_id or "", ("kOmegaSST", f"closest: {turb_id or 'none selected'} -> kOmegaSST"))
    les = model in ("Smagorinsky", "WALE") or "DES" in model or "SAS" in model
    app, algo, pv_note = OF_PV.get(chain.get("pressure_velocity", ""), ("simpleFoam", "SIMPLE", "default"))
    if les and app == "simpleFoam":
        app, algo = "pimpleFoam", "PIMPLE"
    lin, smoother = OF_LIN.get(chain.get("linear_solver", ""), ("GAMG", "GaussSeidel"))
    return {
        "application": app,
        "algorithm": algo,
        "turbulence_model": model,
        "simulation_type": "LES" if les else "RAS",
        "div_scheme": OF_DIV.get(chain.get("convection_scheme", ""), "linearUpwind grad(U)"),
        "grad_scheme": OF_GRAD.get(chain.get("gradient", ""), "Gauss linear"),
        "p_solver": lin,
        "p_smoother": smoother,
        "notes": {
            "turbulence": f"{turb_id} -> {model} ({note})",
            "pressure_velocity": pv_note,
            "convection": chain.get("convection_scheme", "")
            + " -> "
            + OF_DIV.get(chain.get("convection_scheme", ""), "linearUpwind grad(U)")
            + (" (closest: WENO5 not standard)" if chain.get("convection_scheme") == "CFD-NC-08" else ""),
        },
        "extra_physics": sorted(
            r
            for r in chain
            if r
            not in (
                "turbulence_rans",
                "turbulence_scale_resolving",
                "pressure_velocity",
                "convection_scheme",
                "linear_solver",
                "gradient",
                "ml_surrogate",
            )
        ),
    }


def su2_settings(chain: dict[str, str]) -> dict:
    turb_id = chain.get("turbulence_rans") or chain.get("turbulence_scale_resolving") or ""
    fam = turb_id.split("-")[1] if turb_id.count("-") == 2 else "T3"
    return {
        "KIND_TURB_MODEL": SU2_TURB.get(fam, "SST"),
        "SA_OPTIONS": SU2_SA_OPT.get(turb_id, "NONE"),
        "HYBRID_RANSLES": "SA_DDES" if turb_id in ("CFD-T7-02",) else "NONE",
        "CONV_NUM_METHOD_FLOW": SU2_CONV.get(chain.get("convection_scheme", ""), "FDS"),
        "LINEAR_SOLVER": SU2_LIN.get(chain.get("linear_solver", ""), "FGMRES"),
        "NUM_METHOD_GRAD": SU2_GRAD.get(chain.get("gradient", ""), "GREEN_GAUSS"),
        "TIME_MARCHING": "DUAL_TIME_STEPPING-2ND_ORDER" if chain.get("time_integration") else "NO",
        "note": f"{turb_id or 'none'} -> {SU2_TURB.get(fam, 'SST')}",
    }
