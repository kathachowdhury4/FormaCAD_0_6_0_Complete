"""Isolated process entry point for the flow solvers.

Only fixed dispatch routes are allowed. The library's own model
qualification is preserved, never promoted to industrial validation.
"""

import typing as _sl_typing

import contextlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
import numpy as np


def clean(x: "_sl_typing.Any") -> "_sl_typing.Any":
    import dataclasses

    if dataclasses.is_dataclass(x):
        return clean(dataclasses.asdict(x))
    if isinstance(x, np.ndarray):
        if np.iscomplexobj(x):
            return {"real": clean(x.real), "imag": clean(x.imag)}
        if x.size > 10000:
            if np.issubdtype(x.dtype, np.number):
                if not np.isfinite(x).all():
                    raise ValueError("non-finite numerical field")
                return {
                    "shape": list(x.shape),
                    "min": float(np.min(x)),
                    "max": float(np.max(x)),
                    "mean": float(np.mean(x)),
                    "truncated": True,
                }
            return {"shape": list(x.shape), "truncated": True}
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return {"nonfinite": str(x)}
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    return {"unserializable_type": type(x).__name__}


def cavity(p: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    from kernels.engineering.flow.ns2d import lid_driven_cavity

    ns = lid_driven_cavity(p["n"], p["Re"])
    ns.run(t_end=p["duration"], steady_tol=None, max_steps=12000, every=25)
    u, v = ns.cell_velocity()
    return {
        "time": ns.t,
        "target_time_reached": ns.t >= p["duration"] - 1e-8,
        "divergence_max": ns.divergence(),
        "x": ns.xc,
        "y": ns.yc,
        "u": u,
        "v": v,
        "pressure": ns.p,
        "history": ns.history,
        "scope": "Native 2D incompressible transient cavity",
    }


def channel3d(p: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    from kernels.engineering.flow3d.ns3d import NS3D

    ns = NS3D(tuple(p["n"]), tuple(p["lengths"]), p["nu"], walls=(True, False), fx=p["force"])
    steps = ns.run(p["duration"], max_steps=5000)
    return {
        "steps": steps,
        "time": ns.t,
        "divergence_max": ns.divergence_max(),
        "velocity_u": ns.u,
        "velocity_v": ns.v,
        "velocity_w": ns.w,
        "scope": "Periodic streamwise channel, two no-slip y walls, periodic spanwise",
    }


def shock(p: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    from kernels.engineering.flow_advanced.compressible import sod_3d

    x, r, ex, err = sod_3d(axis=p["axis"], n=p["cells"], flux=p["flux"], t=p["duration"])
    return {
        "x": x,
        "density": r,
        "exact_density": ex,
        "mean_absolute_density_error": err,
        "scope": "Sod Riemann benchmark; fixed initial state",
    }


def turbulence(p: "_sl_typing.Any") -> "_sl_typing.Any":
    from kernels.engineering.flow.turbulence import channel

    return channel(p["model"], p["Re_tau"], n=p["cells"], iters=p["iterations"])


def nonnewtonian(p: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    from kernels.engineering.flow_advanced.rheology import pipe_flow, power_law, power_law_pipe_exact

    r, u, Q = pipe_flow(lambda gd: power_law(gd, p["K"], p["index"]), R=p["radius"], G=p["gradient"], n=p["cells"])
    ref, Qexact = power_law_pipe_exact(r, p["radius"], p["gradient"], p["K"], p["index"])
    return {
        "r": r,
        "velocity": u,
        "flow": Q,
        "exact": ref,
        "exact_flow": Qexact,
        "scope": "Fully developed power-law pipe; source numeric method",
    }


def cht(p: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    # Nonconformal kernel: independently discretized conducting solid and
    # advecting fluid blocks. The caller's conductivity ratio is actually used.
    from kernels.engineering.flow_advanced.cht_nonconformal import Block, solve_cht, seg_flux

    blocks = [
        Block(0, 0.5, 12, 9, 1.0),
        Block(0.5, 1.0, 14, 13, p["h_ratio"], u=p["fluid_velocity"], rho_cp=1.0),
    ]
    temp, segs = solve_cht(blocks, 350.0, 293.0)
    flux = np.array([seg_flux(temp, z) for z in segs])
    return {
        "temperature": temp,
        "mortar_flux": flux,
        "interface_heat_flow": float(flux.sum()),
        "interface_segment_count": len(segs),
        "conductivity_ratio": p["h_ratio"],
        "scope": "Native monolithic nonconformal two-block thermal coupling; prescribed fluid velocity",
    }


def partitioned_cht(p: "_sl_typing.Any") -> "_sl_typing.Any":
    from kernels.engineering.flow.fsi import cht_coupled

    return cht_coupled()


def native_fsi(p: "_sl_typing.Any") -> "_sl_typing.Any":
    from kernels.engineering.flow.fsi import flexible_flap

    return flexible_flap(U=p["velocity"], nu=p["nu"], EI=p["EI"], method=p["method"])


def multiphase(p: "_sl_typing.Any") -> "_sl_typing.Any":
    from kernels.engineering.flow.multiphase import dam_break

    return dam_break(a=p["height"], n_per_a=p["cells"], T_end=p["duration"])


def structural_feedback(p: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    """A true partitioned, static interface coupling to the Forma FE engine.
    Immersed staircase fluid geometry, pressure-only, fixed cantilever shape."""
    from kernels.engineering.flow.ns2d import BC, NS2D
    from kernels.engineering.flow.fsi import PartitionedCoupler
    from kernels.structures.examples import node, beam, model
    from kernels.structures.schema import rectangle
    from kernels.structures.advanced_frame import solve_advanced

    n = 4
    length = 0.5
    xs = np.linspace(0, length, n + 1)
    nx = 32
    ny = 8
    Lx = 4.0
    Ly = 1.0
    width = p["width"]
    thick = p["thickness"]
    U = p["velocity"]

    def initial() -> "_sl_typing.Any":
        m = model(
            "CFD frame-coupled cantilever",
            [node("N" + str(i), 0, 0, float(z), [True] * 6 if i == 0 else None) for i, z in enumerate(xs)],
            [beam("M" + str(i), "N" + str(i), "N" + str(i + 1)) for i in range(n)],
            [{"id": "FSI", "uniform": []}],
            [rectangle("S1", width, thick)],
        )
        m["materials"][0]["E"] = p["E"]
        m["materials"][0]["G"] = p["E"] / 2.6
        return m

    state = {}

    def fluid(w: "_sl_typing.Any") -> "_sl_typing.Any":
        if np.max(np.abs(w)) > 0.15:
            raise ValueError("Deflection outside small-deformation immersed-grid scope")
        X, Y = np.meshgrid((np.arange(nx) + 0.5) * Lx / nx, (np.arange(ny) + 0.5) * Ly / ny, indexing="ij")
        solid = (np.abs(X - (1 + np.interp(Y, xs, w))) < thick / 2 + 0.5 * Lx / nx) & (Y < length)
        ns = NS2D(
            Lx,
            Ly,
            nx,
            ny,
            p["nu"],
            {
                "W": BC("inlet", lambda y: 6 * U * y * (1 - y)),
                "E": BC("outlet"),
                "S": BC("wall"),
                "N": BC("wall"),
            },
            solid=solid,
            rho=p["density"],
        )
        previous = state.get("ns")
        if previous is not None:
            ns.u[:] = previous.u
            ns.v[:] = previous.v
        ns.run(steady_tol=3e-4, max_steps=3000, every=25)
        rate = ns.history[-1][1]
        if rate > 3e-4:
            raise ValueError("Fluid inner solve did not meet steady tolerance")
        q = []
        for j in range(n):
            rows = np.where((ns.yc >= xs[j]) & (ns.yc < xs[j + 1]))[0]
            diff = []
            for row in rows:
                cols = np.where(solid[:, row])[0]
                if len(cols):
                    diff.append(ns.p[max(cols.min() - 1, 0), row] - ns.p[min(cols.max() + 1, nx - 1), row])
            if not diff:
                raise ValueError("Empty interface quadrature")
            q.append(float(np.mean(diff)) * width)
        state.update(ns=ns, rate=rate, q=np.array(q), last_geometry=np.asarray(w).copy())
        return state["q"]

    def structure(q: "_sl_typing.Any") -> "_sl_typing.Any":
        m = initial()
        m["cases"][0]["uniform"] = [
            {"member": "M" + str(i), "q": [float(v), 0, 0], "system": "global"} for i, v in enumerate(q)
        ]
        r = solve_advanced(m)["results"]["FSI"]
        state["structural_result"] = r
        state["model"] = m
        return np.array([v["displacement"][0] for v in r["nodal"]])

    coupling = PartitionedCoupler(fluid, structure, method="aitken", tol=1e-3, max_iter=20)
    w = coupling.solve(np.zeros(n + 1))
    # Last paired force/displacement residual; no independent code approval.
    q = state["q"]
    result = state["structural_result"]
    return {
        "interface_displacement_m": w,
        "line_load_N_per_m": q,
        "coupling_residual_history": coupling.history,
        "fluid_divergence_max": state["ns"].divergence(),
        "fluid_steady_rate": state["rate"],
        "structural_equilibrium": result["relative_force_error"],
        "frame_model": state["model"],
        "adoption_allowed": False,
        "scope": "Steady pressure-only 2D immersed-grid CFD coupled to full 3D linear frame FE; not general FSI or approved design",
    }


def code_combos(p: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    from kernels.engineering.civil.code_checks import load_combinations

    rows, env = load_combinations(p["family"], p["effects"])
    return {
        "combinations": rows,
        "envelope": env,
        "scope": "Source simplified combination family screening; edition and local parameters not certified",
    }


def column_pm(p: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    from kernels.engineering.civil.code_checks import column_pm

    return {
        "axial_moment_N_Nmm": column_pm(
            p["b_mm"], p["D_mm"], p["fck_MPa"], p["fy_MPa"], p["bars"], code=p["family"], n=p["samples"]
        ),
        "scope": "Source simplified rectangular stress-block interaction curve; not certified design-code resistance",
    }


ROUTES = {
    "cavity": cavity,
    "channel3d": channel3d,
    "shock": shock,
    "turbulence": turbulence,
    "nonnewtonian": nonnewtonian,
    "cht": cht,
    "partitioned_cht": partitioned_cht,
    "native_fsi": native_fsi,
    "multiphase": multiphase,
    "structural_feedback": structural_feedback,
    "code_combos": code_combos,
    "column_pm": column_pm,
}


def main() -> "None":
    # Bound worker-generated regular file output on platforms with resource limits.
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_FSIZE, (8_000_000, 8_000_000))
    except ImportError:
        pass
    raw = json.load(sys.stdin)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = clean(ROUTES[raw["route"]](raw["params"]))
        out = {"ok": True, "result": result}
    except Exception as e:  # noqa: BLE001 -- subprocess protocol boundary returns explicit blocked status.
        out = {"ok": False, "error": type(e).__name__ + ": " + str(e)[:600]}
    s = json.dumps(out, allow_nan=False, separators=(",", ":"))
    if len(s) > 4000000:
        s = json.dumps({"ok": False, "error": "Output exceeds bounded response size"})
    print(s)


if __name__ == "__main__":
    main()
