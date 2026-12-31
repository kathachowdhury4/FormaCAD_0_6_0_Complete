"""Reference 3D tetrahedral FEA: steady/transient thermal, linear thermoelastic,
modal analysis, and total-Lagrangian compressible neo-Hookean statics.

SI units throughout (m, Pa, N, kg, K). User-supplied conforming tetrahedral mesh.
Pure displacement elements; nearly incompressible locking and industrial mesh
qualification are not solved by this reference implementation.
"""

from __future__ import annotations
from dataclasses import dataclass
import logging, math, warnings
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, eigsh, MatrixRankWarning, factorized
from .core import require, number, integer, vector, InputError

log = logging.getLogger("workbench.fea")


@dataclass(frozen=True)
class Tet:
    nodes: np.ndarray
    volume: float
    gradient: np.ndarray
    B: np.ndarray


def _B(g):
    b = np.zeros((6, 12))
    for i, (x, y, z) in enumerate(g):
        j = i * 3
        b[:, j : j + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]]
    return b


def mesh_tets(nodes, elements):
    require(isinstance(nodes, list) and 4 <= len(nodes) <= 15000, "FEA node budget")
    require(isinstance(elements, list) and 1 <= len(elements) <= 60000, "FEA element budget")
    x = np.asarray([vector(v, 3, "node m", -1e4, 1e4) for v in nodes])
    records = []
    used = set()
    unique = set()
    for row in elements:
        require(isinstance(row, list) and len(row) == 4, "Tet connectivity")
        idx = np.array([integer(i, "node index", 0, len(x) - 1) for i in row])
        key = tuple(sorted(idx))
        require(len(set(idx)) == 4 and key not in unique, "Duplicate or degenerate tet")
        unique.add(key)
        used.update(idx)
        p = x[idx]
        mat = np.column_stack((np.ones(4), p - p[0]))
        det = float(np.linalg.det(mat))
        v = abs(det) / 6
        scale = max(np.linalg.norm(p[i] - p[j]) for i in range(4) for j in range(i))
        require(scale > 0 and v > max(1e-30, scale**3 * 1e-10), "Degenerate or extremely sliver tet")
        inv = np.linalg.inv(mat)
        g = inv[1:, :].T
        records.append(Tet(idx, v, g, _B(g)))
    require(len(used) == len(nodes), "Unused finite element nodes")
    return x, records


def _sparse(blocks, ndof):
    rows = []
    cols = []
    values = []
    for ids, a in blocks:
        rows.extend(np.repeat(ids, len(ids)))
        cols.extend(np.tile(ids, len(ids)))
        values.extend(a.ravel())
    return sparse.coo_matrix((values, (rows, cols)), shape=(ndof, ndof)).tocsr()


def _solve(k, f, fixed):
    n = len(f)
    idx = np.array(sorted(fixed), dtype=int)
    free = np.setdiff1d(np.arange(n), idx)
    u = np.zeros(n)
    if idx.size:
        u[idx] = [fixed[int(i)] for i in idx]
    require(bool(idx.size), "At least one boundary constraint required")
    if free.size:
        rhs = f[free] - k[free, :][:, idx] @ u[idx]
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                u[free] = spsolve(k[free, :][:, free], rhs)
            except (MatrixRankWarning, RuntimeError, ValueError) as exc:
                raise InputError("Singular or failed FE system") from exc
        require(np.isfinite(u).all(), "Nonfinite FE solution")
    residual = k @ u - f
    norm = float(np.linalg.norm(residual[free]))
    require(norm <= 1e-6 * max(1.0, np.linalg.norm(f), np.linalg.norm(k @ u)), "FE equilibrium residual too high")
    return u, residual, free


def _fixed(rows, n, dofs, default=None):
    require(isinstance(rows, list) and 1 <= len(rows) <= n * dofs, "Constraint count")
    fixed = {}
    for r in rows:
        i = integer(r["node"], "fixed node", 0, n - 1)
        if dofs == 1:
            entries = [(i, number(r["value"], "temperature", -1e6, 1e6))]
        else:
            j = integer(r["component"], "displacement component", 0, 2)
            entries = [(i * 3 + j, number(r.get("value", default or 0), "prescribed displacement", -1e3, 1e3))]
        for i, v in entries:
            require(i not in fixed or abs(fixed[i] - v) < 1e-10, "Conflicting prescribed values")
            fixed[i] = v
    return fixed


def thermal(nodes, elements, conductivity, fixed, loads=None, capacity=None, initial=None, dt=None, steps=0):
    x, tets = mesh_tets(nodes, elements)
    n = len(x)
    if isinstance(conductivity, list):
        c = np.asarray([vector(v, 3, "conductivity row", -1e8, 1e8) for v in conductivity])
        require(
            c.shape == (3, 3) and np.allclose(c, c.T) and np.min(np.linalg.eigvalsh(c)) > 0, "Conductivity must be SPD"
        )
    else:
        c = np.eye(3) * number(conductivity, "conductivity W/(m K)", 1e-9, 1e8)
    k = _sparse(((t.nodes, t.volume * t.gradient @ c @ t.gradient.T) for t in tets), n)
    f = np.zeros(n)
    for r in loads or []:
        f[integer(r["node"], "heat node", 0, n - 1)] += number(r["watts"], "nodal heat W", -1e12, 1e12)
    bc = _fixed(fixed, n, 1)
    if steps:
        count = integer(steps, "time steps", 1, 2000)
        step = number(dt, "time step", 1e-9, 1e9)
        cap = number(capacity, "volumetric heat capacity J/(m3 K)", 1e-8, 1e12)
        lump = np.zeros(n)
        for tet in tets:
            lump[tet.nodes] += cap * tet.volume / 4
        mass = sparse.diags(lump)
        temp = np.asarray(vector(initial, n, "initial temperatures", -1e6, 1e6))
        for i, v in bc.items():
            temp[i] = v
        times = [0.0]
        history = [temp.tolist()]
        idx = np.array(sorted(bc))
        free = np.setdiff1d(np.arange(n), idx)
        a = (k + mass / step).tocsr()
        solver = factorized(a[free, :][:, free].tocsc()) if len(free) else None
        fixedvec = np.array([bc[int(i)] for i in idx])
        for j in range(count):
            rhs = f + mass @ temp / step
            if solver is not None:
                temp[free] = solver(rhs[free] - a[free, :][:, idx] @ fixedvec)
            require(np.isfinite(temp).all(), "Failed transient thermal solve")
            times.append((j + 1) * step)
            history.append(temp.tolist())
        result = {
            "temperature_K": temp.tolist(),
            "time_s": times,
            "history_K": history,
            "method": "implicit Euler with lumped thermal mass",
        }
    else:
        temp, reactions, free = _solve(k, f, bc)
        result = {
            "temperature_K": temp.tolist(),
            "reaction_heat_W": reactions.tolist(),
            "free_residual_W": float(np.linalg.norm(reactions[free])),
            "method": "steady Galerkin tet4",
        }
    result["heat_flux_W_m2"] = [(-c @ (t.gradient.T @ temp[t.nodes])).tolist() for t in tets]
    result["qualified"] = False
    return result


def _material(E, nu):
    E = number(E, "Young modulus Pa", 1e-3, 1e14)
    nu = number(nu, "Poisson ratio", -0.49, 0.49)
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[:3, :3] += 2 * mu * np.eye(3)
    D[3:, 3:] = mu * np.eye(3)
    return D, mu, lam


def _ids(t):
    return np.array([3 * i + j for i in t.nodes for j in range(3)])


def _von(s):
    x, y, z, a, b, c = s
    return math.sqrt(max(0.0, 0.5 * ((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2) + 3 * (a * a + b * b + c * c)))


def linear(
    nodes, elements, E, nu, fixed, loads=None, density=None, temperature_K=None, reference_K=293.15, alpha=None, modes=0
):
    x, tets = mesh_tets(nodes, elements)
    n = len(x)
    nd = 3 * n
    D, _, _ = _material(E, nu)
    k = _sparse(((_ids(t), t.volume * t.B.T @ D @ t.B) for t in tets), nd)
    f = np.zeros(nd)
    for r in loads or []:
        i = integer(r["node"], "force node", 0, n - 1)
        f[3 * i : 3 * i + 3] += vector(r["force_N"], 3, "force", -1e15, 1e15)
    thermal_strains = []
    temps = np.asarray(vector(temperature_K, n, "temperature", -1e6, 1e6)) if temperature_K is not None else None
    if temps is not None:
        coef = number(alpha, "thermal expansion /K", -1e-2, 1e-2)
        ref = number(reference_K, "stress free temperature", -1e6, 1e6)
    for t in tets:
        eth = np.zeros(6)
        if temps is not None:
            eth[:3] = coef * (np.mean(temps[t.nodes]) - ref)
            f[_ids(t)] += t.volume * t.B.T @ D @ eth
        thermal_strains.append(eth)
    bc = _fixed(fixed, n, 3)
    u, r, free = _solve(k, f, bc)
    stresses = []
    energy = 0.0
    for t, eth in zip(tets, thermal_strains):
        strain = t.B @ u[_ids(t)] - eth
        s = D @ strain
        stresses.append({"stress_Pa": s.tolist(), "von_mises_Pa": _von(s)})
        energy += 0.5 * t.volume * float(strain @ s)
    out = {
        "displacement_m": u.reshape(n, 3).tolist(),
        "reaction_N": r.reshape(n, 3).tolist(),
        "stresses": stresses,
        "strain_energy_J": energy,
        "equilibrium_residual_N": float(np.linalg.norm(r[free])),
        "qualified": False,
        "method": "linear small-strain tetrahedral displacement model",
    }
    if modes:
        modes = integer(modes, "mode count", 1, 50)
        rho = number(density, "density kg/m3", 1e-6, 1e8)
        require(len(free) > modes, "Too few unconstrained DOF for modal extraction")
        mass = np.zeros(nd)
        for t in tets:
            mass[_ids(t)] += rho * t.volume / 4
        mm = sparse.diags(mass[free])
        kk = k[free, :][:, free].tocsc()
        try:
            vals, vec = eigsh(kk, k=modes, M=mm, sigma=0, which="LM")
        except (RuntimeError, ValueError) as exc:
            raise InputError("Modal solver failed") from exc
        require(np.all(vals > 0), "Mechanism or nonpositive modes detected")
        order = np.argsort(vals)
        shapes = []
        for j in order:
            v = np.zeros(nd)
            v[free] = vec[:, j]
            shapes.append(v.reshape(n, 3).tolist())
        out["frequencies_Hz"] = (np.sqrt(vals[order]) / (2 * np.pi)).tolist()
        out["mode_shapes"] = shapes
    return out


def nonlinear(nodes, elements, E, nu, fixed, loads, steps=10, max_iterations=40, residual_tol=1e-7):
    """Total Lagrangian compressible neo-Hookean material and exact tangent.
    Newton with backtracking and adaptive load subdivision. No contact mechanics.
    """
    x, tets = mesh_tets(nodes, elements)
    n = len(x)
    nd = 3 * n
    require(nd <= 9000 and len(tets) <= 12000, "Nonlinear DOF budget")
    _, mu, lam = _material(E, nu)
    require(lam >= 0, "Reference nonlinear material needs nonnegative Lamé lambda")
    count = integer(steps, "load steps", 1, 100)
    limit = integer(max_iterations, "Newton iterations", 2, 100)
    rtol = number(residual_tol, "residual tolerance", 1e-10, 1e-3)
    f = np.zeros(nd)
    for r in loads:
        i = integer(r["node"], "node", 0, n - 1)
        f[3 * i : 3 * i + 3] += vector(r["force_N"], 3, "force", -1e15, 1e15)
    bc = _fixed(fixed, n, 3)
    require(all(abs(v) < 1e-14 for v in bc.values()), "Nonlinear solver supports zero prescribed displacement only")
    free = np.setdiff1d(np.arange(nd), list(bc))
    require(len(free) > 0, "No free DOF")
    u = np.zeros(nd)

    def assemble(q, tangent):
        fint = np.zeros(nd)
        blocks = []
        jmin = float("inf")
        energy = 0.0
        for t in tets:
            ids = _ids(t)
            G = t.gradient
            F = np.eye(3) + q[ids].reshape(4, 3).T @ G
            J = np.linalg.det(F)
            if J <= 0.02:
                return None
            L = math.log(J)
            A = np.linalg.inv(F).T
            P = mu * (F - A) + lam * L * A
            fint[ids] += t.volume * (G @ P.T).ravel()
            jmin = min(jmin, float(J))
            energy += t.volume * (mu / 2 * (np.sum(F * F) - 3) - mu * L + lam / 2 * L * L)
            if tangent:
                K = np.zeros((12, 12))
                for j in range(12):
                    dF = np.zeros((3, 3))
                    dF[j % 3, :] = G[j // 3]
                    dP = mu * dF + (mu - lam * L) * (A @ dF.T @ A) + lam * np.sum(A * dF) * A
                    K[:, j] = t.volume * (G @ dP.T).ravel()
                blocks.append((ids, K))
        return fint, (_sparse(blocks, nd) if tangent else None), jmin, energy

    history = []
    factor = 0.0
    increment = 1 / count
    while factor < 1 - 1e-12:
        target = min(1.0, factor + increment)
        trial = u.copy()
        converged = False
        resnorm = float("inf")
        for iteration in range(limit):
            out = assemble(trial, True)
            if out is None:
                break
            fint, K, jmin, energy = out
            res = target * f - fint
            resnorm = float(np.linalg.norm(res[free]))
            if resnorm <= rtol * max(1.0, np.linalg.norm(target * f[free])):
                converged = True
                break
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", MatrixRankWarning)
                    du = spsolve(K[free, :][:, free], res[free])
            except (RuntimeError, ValueError, MatrixRankWarning):
                break
            if not np.isfinite(du).all():
                break
            accepted = False
            for p in range(14):
                candidate = trial.copy()
                candidate[free] += du * 2**-p
                check = assemble(candidate, False)
                if check is not None and np.linalg.norm((target * f - check[0])[free]) < resnorm:
                    trial = candidate
                    accepted = True
                    break
            if not accepted:
                break
        if converged:
            factor = target
            u = trial
            history.append(
                {
                    "load_factor": factor,
                    "iterations": iteration + 1,
                    "residual_N": resnorm,
                    "minimum_J": jmin,
                    "strain_energy_J": energy,
                }
            )
            increment = min(1 / count, increment * 1.5)
        else:
            increment /= 2
            if increment < 1e-5 or len(history) > 1000:
                break
    final = assemble(u, False)
    require(final is not None, "Invalid converged state")
    return {
        "converged": factor >= 1 - 1e-12,
        "load_factor": factor,
        "displacement_m": u.reshape(n, 3).tolist(),
        "reaction_N": (final[0] - factor * f).reshape(n, 3).tolist(),
        "history": history,
        "qualified": False,
        "scope": "compressible neo-Hookean material, load control and tetra4; no contact, buckling branch tracing or plasticity",
    }
