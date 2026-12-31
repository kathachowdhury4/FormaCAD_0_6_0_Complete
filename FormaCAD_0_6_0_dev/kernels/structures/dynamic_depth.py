"""Sparse complex harmonic and generalized-alpha structural dynamics.

Small-displacement prismatic Euler–Bernoulli frames, consistent mass,
stationary supports and explicit nodal excitations. No implicit model upgrade.
"""

from dataclasses import dataclass
from typing import Callable, Any
import logging
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from kernels.structures.schema import require, num, integer, vector, items, obj, index_hash, ModelError
from kernels.structures.sparse_core import SparseSystem
from kernels.structures.sparse_plus import frame_matrices
from kernels.structures.engine import plain

LOG = logging.getLogger(__name__)


@dataclass
class DynamicSystem:
    """Validated sparse mass, stiffness and damping blocks with DOF scaling."""

    model: dict
    K: sparse.csc_matrix
    M: sparse.csc_matrix
    C: sparse.csc_matrix
    free: np.ndarray
    scaling: np.ndarray
    force: np.ndarray
    probes: list

    @classmethod
    def create(
        cls, model: dict, loads: list[dict], probes: list[dict], mass_damping: float, stiffness_damping: float
    ) -> "DynamicSystem":
        m, K, M, free, _ = frame_matrices(model)
        fixed = np.setdiff1d(np.arange(K.shape[0]), free)
        SparseSystem(K, fixed)  # Fail on a mechanism before dynamic factorization.
        require(np.all(M.diagonal()[free] > 0), "Positive mass on free coordinates required")
        C = num(mass_damping, "mass damping", 0, 1e5) * M + num(stiffness_damping, "stiffness damping", 0, 1e5) * K
        nd = {n["id"]: i for i, n in enumerate(m["nodes"])}
        F = np.zeros(K.shape[0])
        for row in items(loads, "nodal excitation", 10000, 1):
            obj(row, ("node", "f"), ("node", "f"), "excitation")
            require(isinstance(row["node"], str) and row["node"] in nd, "Unknown excitation node")
            i = nd[row["node"]] * 6
            F[i : i + 6] += vector(row["f"], 6, "excitation N/Nm", -1e12, 1e12)
        require(
            np.linalg.norm(F[free]) > 0 and not np.any(F[fixed]),
            "Nonzero excitation must act only on free coordinates",
        )
        selected = []
        for row in items(probes, "output probes", 100, 1):
            obj(row, ("node", "dof"), ("node", "dof"), "probe")
            require(isinstance(row["node"], str) and row["node"] in nd, "Unknown probe node")
            j = integer(row["dof"], "probe DOF", 0, 5)
            selected.append((row["node"], j, nd[row["node"]] * 6 + j))
        require(len(set(selected)) == len(selected), "Duplicate output probe")
        k, mass = K[free, :][:, free].tocsc(), M[free, :][:, free].tocsc()
        c = C[free, :][:, free].tocsc()
        return cls(m, k, mass, c, free, 1 / np.sqrt(k.diagonal()), F[free], selected)

    def factor(self, matrix: sparse.spmatrix) -> Callable[[np.ndarray], np.ndarray]:
        """Congruence scaling, explicit failure and reusable sparse LU."""
        D = sparse.diags(self.scaling)
        try:
            lu = splu((D @ matrix @ D).tocsc(), permc_spec="COLAMD")
        except RuntimeError as exc:
            raise ModelError("Dynamic system singular at requested parameters") from exc

        def solve(rhs: np.ndarray) -> np.ndarray:
            x = self.scaling * lu.solve(self.scaling * rhs)
            r = matrix @ x - rhs
            require(
                np.isfinite(x).all() and np.linalg.norm(r) <= 1e-7 * max(1e-12, np.linalg.norm(rhs)),
                "Dynamic linear solve residual too large",
            )
            return x

        return solve

    def values(self, u: np.ndarray) -> np.ndarray:
        """Recover restrained probe values as exactly zero."""
        full = np.zeros(len(self.model["nodes"]) * 6, dtype=u.dtype)
        full[self.free] = u
        return full[[j for _, _, j in self.probes]]

    def metadata(self) -> dict[str, Any]:
        return {
            "model_sha256": index_hash(self.model),
            "free_dofs": len(self.free),
            "stiffness_nonzeros": self.K.nnz,
            "mass_nonzeros": self.M.nnz,
            "probes": [{"node": n, "dof": j} for n, j, _ in self.probes],
            "scope": "Linear EB frame dynamics with stationary supports; only explicit excitation used",
        }


def harmonic_frame(
    model: dict,
    loads: list[dict],
    probes: list[dict],
    frequencies_hz: list[float],
    mass_damping: float = 0.0,
    stiffness_damping: float = 0.0,
) -> dict:
    """Direct complex harmonic frequency response with phase and dissipation.

    F(t)=Re(F exp(i omega t)), U solves (K+i omega C-omega² M)U=F.
    """
    sys = DynamicSystem.create(model, loads, probes, mass_damping, stiffness_damping)
    freq = vector(frequencies_hz, len(items(frequencies_hz, "frequencies", 300, 1)), "Hz", 0, 1e6)
    require(all(b > a for a, b in zip(freq, freq[1:], strict=False)), "Frequencies must increase strictly")
    require(len(freq) * len(sys.free) <= 600000, "Frequency sweep exceeds work budget")
    rows = []
    for h in freq:
        w = 2 * np.pi * h
        A = (sys.K - w * w * sys.M + 1j * w * sys.C).tocsc()
        u = sys.factor(A)(sys.force.astype(complex))
        p = sys.values(u)
        power = float(0.5 * w * w * np.vdot(u, sys.C @ u).real)
        supplied = float(0.5 * np.vdot(sys.force, 1j * w * u).real)
        require(
            abs(power - supplied) <= 1e-7 * max(1.0, abs(power), abs(supplied)),
            "Harmonic power balance mismatch",
        )
        rows.append(
            {
                "frequency_hz": h,
                "real": p.real,
                "imag": p.imag,
                "amplitude": np.abs(p),
                "phase_rad": np.angle(p),
                "mean_dissipation_w": power,
                "mean_input_w": supplied,
                "relative_residual": np.linalg.norm(A @ u - sys.force) / np.linalg.norm(sys.force),
            }
        )
    LOG.info("Harmonic sweep solved %s frequencies, %s DOFs", len(rows), len(sys.free))
    return plain({**sys.metadata(), "method": "direct sparse complex frequency response", "samples": rows})


def _integrate(sys: DynamicSystem, dt: float, factors: list[float] | np.ndarray, rho: float) -> list[dict]:
    """Chung–Hulbert generalized-alpha; stage equilibrium checked at each step."""
    am = (2 * rho - 1) / (rho + 1)
    af = rho / (rho + 1)
    gamma = 0.5 + af - am
    beta = 0.25 * (1 + af - am) ** 2
    K, M, C, F = sys.K, sys.M, sys.C, sys.force
    u = np.zeros(len(F))
    v = u.copy()
    a = sys.factor(M)(factors[0] * F)
    eff = (1 - am) * M + (1 - af) * gamma * dt * C + (1 - af) * beta * dt * dt * K
    solve = sys.factor(eff)
    initial_energy = float(0.5 * (v @ (M @ v) + u @ (K @ u)))
    rows = [
        {
            "time_s": 0.0,
            "displacement": sys.values(u),
            "velocity": sys.values(v),
            "acceleration": sys.values(a),
            "energy_j": initial_energy,
            "stage_residual": 0.0,
        }
    ]
    for i, (f0, f1) in enumerate(zip(factors, factors[1:], strict=False), 1):
        up = u + dt * v + dt * dt * (0.5 - beta) * a
        vp = v + dt * (1 - gamma) * a
        force = ((1 - af) * f1 + af * f0) * F
        an = solve(force - am * (M @ a) - C @ ((1 - af) * vp + af * v) - K @ ((1 - af) * up + af * u))
        un, vn = up + beta * dt * dt * an, vp + gamma * dt * an
        im = M @ ((1 - am) * an + am * a)
        ic = C @ ((1 - af) * vn + af * v)
        ik = K @ ((1 - af) * un + af * u)
        res = np.linalg.norm(im + ic + ik - force) / max(
            1e-12, np.linalg.norm(im) + np.linalg.norm(ic) + np.linalg.norm(ik) + np.linalg.norm(force)
        )
        require(res < 1e-7, "Generalized-alpha stage equilibrium failed")
        u, v, a = un, vn, an
        rows.append(
            {
                "time_s": i * dt,
                "displacement": sys.values(u),
                "velocity": sys.values(v),
                "acceleration": sys.values(a),
                "energy_j": 0.5 * (v @ (M @ v) + u @ (K @ u)),
                "stage_residual": res,
            }
        )
    return rows


def generalized_alpha_frame(
    model: dict,
    loads: list[dict],
    probes: list[dict],
    dt: float,
    load_factors: list[float],
    spectral_radius: float = 0.8,
    mass_damping: float = 0.0,
    stiffness_damping: float = 0.0,
    refine: bool = True,
) -> dict:
    """Implicit transient response with optional half-step comparison, no false convergence claim."""
    sys = DynamicSystem.create(model, loads, probes, mass_damping, stiffness_damping)
    dt = num(dt, "time increment", 1e-7, 100.0, strict=True)
    rho = num(spectral_radius, "high frequency spectral radius", 0, 1)
    factors = vector(load_factors, len(items(load_factors, "load history", 2001, 2)), "load factor", -1e6, 1e6)
    require(type(refine) is bool, "refine must be boolean")
    require(len(sys.free) * len(factors) * (3 if refine else 1) <= 3000000, "Transient exceeds work budget")
    coarse = _integrate(sys, dt, factors, rho)
    comparison = None
    if refine:
        fine = _integrate(
            sys, dt / 2, np.interp(np.arange(2 * len(factors) - 1) / 2, np.arange(len(factors)), factors), rho
        )
        a = np.array([r["displacement"] for r in coarse])
        b = np.array([r["displacement"] for r in fine[::2]])
        # Normalize each probe individually; m and rad never combined as a single norm.
        errors = np.max(abs(a - b), axis=0)
        scale = np.max(abs(b), axis=0)
        comparison = {
            "half_step_s": dt / 2,
            "max_absolute_difference_per_probe": errors,
            "relative_peak_difference_per_probe": [
                float(e / s) if s > 1e-14 else None for e, s in zip(errors, scale, strict=True)
            ],
            "scope": "Two discretizations at shared sample times; not a certified error bound",
        }
    LOG.info(
        "Generalized-alpha transient solved %s samples, %s DOFs; refine=%s",
        len(coarse),
        len(sys.free),
        refine,
    )
    return plain(
        {
            **sys.metadata(),
            "method": "generalized-alpha",
            "spectral_radius": rho,
            "samples": coarse,
            "half_step_comparison": comparison,
            "maximum_stage_residual": max(r["stage_residual"] for r in coarse),
        }
    )


def modal_mesh_refinement(model: dict, count: int = 3, subdivisions: list[int] | None = None) -> dict:
    """Compare vibration modes across uniform collinear member mesh refinement.

    Match successive frequencies using MAC on common original node coordinates.
    Rotation components use the median original span as a characteristic length.
    Mode ambiguities and unconverged pairs are reported, not silently certified.
    """
    from scipy.optimize import linear_sum_assignment
    from kernels.structures.sparse_plus import modes
    from kernels.structures.advanced_frame import extended_model
    from kernels.structures.model_edit import subdivide_advanced

    m = extended_model(model)
    n = integer(count, "mode count", 1, 12)
    levels = [1, 2, 4] if subdivisions is None else items(subdivisions, "mesh levels", 4, 2)
    levels = [integer(k, "segments per original member", 1, 8) for k in levels]
    require(
        levels[0] == 1 and all(b > a for a, b in zip(levels, levels[1:], strict=False)),
        "Mesh levels must begin at 1 and increase strictly",
    )
    require(
        len(m["members"]) <= 50 and len(m["members"]) * levels[-1] <= 400,
        "Modal refinement exceeds bounded work budget",
    )
    nd = {r["id"]: np.array(r["xyz"]) for r in m["nodes"]}
    length = float(np.median([np.linalg.norm(nd[b["i"]] - nd[b["j"]]) for b in m["members"]]))
    scale = np.array([1, 1, 1, length, length, length])
    previous = None
    results = []
    for level in levels:
        mesh = m
        if level > 1:
            # Every split starts from an independently copied original model and
            # retains original node identity and support/load lineage.
            for e in m["members"]:
                mesh = subdivide_advanced(mesh, e["id"], [j / level for j in range(1, level)])["model"]
        rr = modes(mesh, n)
        ids = {r["id"]: i for i, r in enumerate(mesh["nodes"])}
        common_idx = [ids[r["id"]] for r in m["nodes"]]
        shapes = np.array([(np.array(r["shape"])[common_idx] * scale).ravel() for r in rr["modes"]])
        norms = np.linalg.norm(shapes, axis=1)
        unit = np.divide(shapes, norms[:, None], out=np.zeros_like(shapes), where=norms[:, None] > 1e-14)
        fs = np.array([r["frequency_hz"] for r in rr["modes"]])
        matches = []
        if previous is not None:
            old_unit, old_f = previous
            mac = np.abs(old_unit @ unit.T) ** 2
            old, new = linear_sum_assignment(-mac)
            for i, j in zip(old, new, strict=True):
                score = float(mac[i, j])
                second = sorted(mac[i], reverse=True)[1] if n > 1 else 0.0
                diff = float(abs(fs[j] - old_f[i]) / fs[j])
                near_repeated = any(k != j and abs(fs[k] - fs[j]) / fs[j] < 0.005 for k in range(n))
                matches.append(
                    {
                        "previous_mode": int(i + 1),
                        "current_mode": int(j + 1),
                        "mac": score,
                        "relative_frequency_difference": diff,
                        "ambiguous": bool(score < 0.85 or score - second < 0.05 or near_repeated),
                    }
                )
        results.append(
            {
                "segments_per_original_member": level,
                "nodes": len(mesh["nodes"]),
                "members": len(mesh["members"]),
                "frequencies_hz": fs,
                "eigen_residuals": [r["relative_residual"] for r in rr["modes"]],
                "matches_to_previous": matches,
            }
        )
        previous = unit, fs
    LOG.info("Modal refinement executed %s mesh levels with %s requested modes", len(levels), n)
    return plain(
        {
            "model_sha256": index_hash(m),
            "levels": results,
            "characteristic_rotation_length_m": length,
            "scope": "Uniform EB frame h-refinement; common-node MAC is a diagnostic, not a rigorous error bound. Repeated or poorly observed modes are ambiguous.",
        }
    )
