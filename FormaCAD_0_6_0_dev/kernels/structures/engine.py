"""Research 3-D frame/truss solver. CFDE stiffness/transformation reused verbatim;
strict validation, distributed/thermal loading, equilibrium, modal and buckling
algorithms added in this product. SI throughout. No design code certification."""

import typing as _sl_typing

from dataclasses import dataclass
import numpy as np
from scipy import linalg
from kernels.structures.schema import validate, require, ModelError, index_hash, integer
from kernels.structures.reference_frame3d import Frame3D
from kernels.structures import __version__


def norm(x: "_sl_typing.Any") -> "float":
    return float(np.linalg.norm(x))


def plain(x: "_sl_typing.Any") -> "_sl_typing.Any":
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.generic):
        return plain(x.item())
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        raise ModelError("Nonfinite numerical result")
    return x


@dataclass
class Element:
    id: str
    i: int
    j: int
    kind: str
    dofs: np.ndarray
    L: float
    T: np.ndarray
    k: np.ndarray
    material: dict
    section: dict


def local_stiffness(
    properties: "_sl_typing.Any",
    L: "_sl_typing.Any",
    kind: "_sl_typing.Any",
    theory: "_sl_typing.Any",
    section: "_sl_typing.Any",
) -> "_sl_typing.Any":
    if kind == "truss":
        k = np.zeros((12, 12))
        k[np.ix_([0, 6], [0, 6])] = properties["E"] * properties["A"] / L * np.array([[1.0, -1.0], [-1.0, 1.0]])
        return k
    k = Frame3D._kl(properties, L)
    if theory == "timoshenko":
        E, G, A = properties["E"], properties["G"], properties["A"]
        for v, r, I, s, kappa in [
            (1, 5, properties["Iz"], 1, section["ky"]),
            (2, 4, properties["Iy"], -1, section["kz"]),
        ]:
            phi = 12 * E * I / (kappa * G * A * L**2)
            c = E * I / (L**3 * (1 + phi))
            b = c * np.array(
                [
                    [12, 6 * L, -12, 6 * L],
                    [6 * L, (4 + phi) * L**2, -6 * L, (2 - phi) * L**2],
                    [-12, -6 * L, 12, -6 * L],
                    [6 * L, (2 - phi) * L**2, -6 * L, (4 + phi) * L**2],
                ]
            )
            S = np.diag([1, s, 1, s])
            idx = [v, r, v + 6, r + 6]
            k[np.ix_(idx, idx)] = S @ b @ S
    return k


def consistent_mass(e: "_sl_typing.Any") -> "_sl_typing.Any":
    # EB interpolation, consistent translational mass, rotary inertia about x.
    m = e.material["rho"] * e.section["A"] * e.L
    L = e.L
    M = np.zeros((12, 12))
    if m == 0:
        return M
    if e.kind == "truss":
        for d in range(3):
            M[np.ix_([d, d + 6], [d, d + 6])] = m / 6 * np.array([[2, 1], [1, 2]])
        return M
    M[np.ix_([0, 6], [0, 6])] = m / 6 * np.array([[2, 1], [1, 2]])
    M[np.ix_([3, 9], [3, 9])] = (e.material["rho"] * (e.section["Iy"] + e.section["Iz"]) * L / 6) * np.array(
        [[2, 1], [1, 2]]
    )
    b = (
        m
        / 420
        * np.array(
            [
                [156, 22 * L, 54, -13 * L],
                [22 * L, 4 * L**2, 13 * L, -3 * L**2],
                [54, 13 * L, 156, -22 * L],
                [-13 * L, -3 * L**2, -22 * L, 4 * L**2],
            ]
        )
    )
    for idx, s in [([1, 5, 7, 11], 1), ([2, 4, 8, 10], -1)]:
        S = np.diag([1, s, 1, s])
        M[np.ix_(idx, idx)] = S @ b @ S
    return M


def uniform_equivalent(q: "_sl_typing.Any", L: "_sl_typing.Any") -> "_sl_typing.Any":
    qx, qy, qz = q
    return np.array(
        [
            qx * L / 2,
            qy * L / 2,
            qz * L / 2,
            0,
            -qz * L**2 / 12,
            qy * L**2 / 12,
            qx * L / 2,
            qy * L / 2,
            qz * L / 2,
            0,
            qz * L**2 / 12,
            -qy * L**2 / 12,
        ]
    )


class System:
    def __init__(self, model: "_sl_typing.Any", theory: "str" = "euler") -> "None":
        require(theory in ("euler", "timoshenko"), "theory must be euler or timoshenko")
        self.model = validate(model)
        self.theory = theory
        m = self.model
        self.ids = [n["id"] for n in m["nodes"]]
        self.nd = {i: n for n, i in enumerate(self.ids)}
        self.xyz = np.array([n["xyz"] for n in m["nodes"]])
        self.mats = {x["id"]: x for x in m["materials"]}
        self.secs = {x["id"]: x for x in m["sections"]}
        self.fixed = np.array(
            [6 * n + d for n, node in enumerate(m["nodes"]) for d, b in enumerate(node["fix"]) if b],
            dtype=int,
        )
        self.K = np.zeros((6 * len(self.ids),) * 2)
        self.M = self.K.copy()
        self.M_lumped = self.K.copy()
        self.elements = []
        self.frame_nodes = set()
        self.raw_kernel = Frame3D()
        for p in self.xyz:
            self.raw_kernel.node(*p)
        for member in m["members"]:
            a, b = self.nd[member["i"]], self.nd[member["j"]]
            mat = self.mats[member["material"]]
            sec = self.secs[member["section"]]
            properties = {**mat, **sec, "rel": False}
            idx = self.raw_kernel.member(
                a,
                b,
                mat["E"],
                mat["G"],
                sec["A"],
                sec["Iy"],
                sec["Iz"],
                sec["J"],
                rho=mat["rho"],
                vecxz=member.get("ref"),
            )
            T, L = self.raw_kernel._T(self.raw_kernel.elems[idx])
            dof = np.r_[np.arange(6 * a, 6 * a + 6), np.arange(6 * b, 6 * b + 6)]
            k = local_stiffness(properties, L, member["kind"], theory, sec)
            e = Element(member["id"], a, b, member["kind"], dof, float(L), T, k, mat, sec)
            self.elements.append(e)
            ix = np.ix_(dof, dof)
            self.K[ix] += T.T @ k @ T
            self.M[ix] += T.T @ consistent_mass(e) @ T
            self.M_lumped[ix] += T.T @ self.raw_kernel._ml(self.raw_kernel.elems[idx], L) @ T
            if e.kind == "frame":
                self.frame_nodes.update([a, b])
        for i, n in enumerate(m["nodes"]):
            for j in range(3):
                self.M[6 * i + j, 6 * i + j] += n["mass_kg"]
                self.M_lumped[6 * i + j, 6 * i + j] += n["mass_kg"]
        self.el = {e.id: e for e in self.elements}
        require(np.isfinite(self.K).all() and np.isfinite(self.M).all(), "assembly overflow")
        all_free = np.setdiff1d(np.arange(len(self.K)), self.fixed)
        # Only rotations of pin-jointed-only nodes are physically absent, not mechanisms.
        self.inactive = np.array([j for j in all_free if j % 6 >= 3 and j // 6 not in self.frame_nodes], dtype=int)
        self.free = np.setdiff1d(all_free, self.inactive)
        self.Kf = self.K[np.ix_(self.free, self.free)]
        if len(self.free):
            diag = np.diag(self.Kf)
            require(np.all(diag > 0), "Unrestrained zero-stiffness translational or frame DOF")
            self.D = 1 / np.sqrt(diag)
            self.Ks = self.D[:, None] * self.Kf * self.D[None, :]
            eigen = linalg.eigvalsh(self.Ks, check_finite=True)
            require(
                eigen[0] > max(1e-11, eigen[-1] * 1e-12),
                "Mechanism, instability or excessively ill-conditioned model",
            )
            self.condition = float(eigen[-1] / eigen[0])
            self.factor = linalg.cho_factor(self.Ks)
        else:
            self.D = np.array([])
            self.Ks = np.zeros((0, 0))
            self.condition = 1.0
            self.factor = None

    def load_case(self, case: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        F = np.zeros(len(self.K))
        fl = [np.zeros(12) for _ in self.elements]
        qs = [np.zeros(3) for _ in self.elements]
        indices = {e.id: i for i, e in enumerate(self.elements)}

        def uniform(i: "_sl_typing.Any", q: "_sl_typing.Any") -> "None":
            e = self.elements[i]
            qs[i] += q
            fl[i] += uniform_equivalent(q, e.L)

        for l in case["nodal"]:
            nd = self.nd[l["node"]]
            F[6 * nd : 6 * nd + 6] += l["f"]
        for l in case["uniform"]:
            e = self.el[l["member"]]
            q = np.array(l["q"])
            if l["system"] == "global":
                q = e.T[:3, :3] @ q
            uniform(indices[e.id], q)
        g = np.array(case["gravity"])
        for i, e in enumerate(self.elements):
            q = e.material["rho"] * e.section["A"] * g
            if e.kind == "frame":
                uniform(i, e.T[:3, :3] @ q)
            else:
                # Ideal pin-jointed members: gravity apportioned directly to joint forces.
                for n in (e.i, e.j):
                    F[6 * n : 6 * n + 3] += q * e.L / 2
        for n, node in enumerate(self.model["nodes"]):
            F[6 * n : 6 * n + 3] += g * node["mass_kg"]
        for l in case["thermal"]:
            e = self.el[l["member"]]
            f = e.material["E"] * e.section["A"] * e.material["alpha"] * l["delta_k"]
            fl[indices[e.id]][[0, 6]] += np.array([-f, f])
        for e, f in zip(self.elements, fl, strict=False):
            F[e.dofs] += e.T.T @ f
        require(np.isfinite(F).all(), "nonfinite load vector")
        require(
            not len(self.inactive) or np.max(abs(F[self.inactive])) < 1e-10,
            "Moment applied to an inactive truss-only rotation",
        )
        return F, fl, qs

    def solve_vector(self, F: "_sl_typing.Any", compare_bio: "bool" = False) -> "tuple[_sl_typing.Any, ...]":
        U = np.zeros(len(self.K))
        b = F[self.free]
        base_meta = {
            "method": "equilibrated Cholesky",
            "scaled_condition": self.condition,
            "bio_candidate": "not requested",
            "retained": "baseline",
            "relative_residual": 0.0,
        }
        if not len(self.free):
            return U, base_meta
        y = linalg.cho_solve(self.factor, self.D * b)
        u = self.D * y
        U[self.free] = u
        scale = max(norm(b), 1.0)
        err = norm(self.Kf @ u - b) / scale
        base_meta["relative_residual"] = err
        require(err <= 1e-7, "Static equilibrium residual exceeds tolerance")
        if compare_bio:
            if len(self.free) > 100:
                base_meta["bio_candidate"] = "not applicable: Bio MATH-001 matrix order limited to 100"
            else:
                try:
                    from kernels.quantitative import execute

                    rhs = self.D * b
                    scale2 = max(norm(rhs), 1.0)
                    out = execute("MATH-001-01", {"A": self.Ks.tolist(), "b": (rhs / scale2).tolist()})
                    candidate = self.D * np.array(out["value"]["x"]) * scale2
                    err2 = norm(self.Kf @ candidate - b) / scale
                    equivalent = norm(candidate - u) <= 1e-7 * max(norm(u), 1e-12)
                    # A genuinely material numerical improvement is required; a tiny
                    # round-off change is not an upgraded physical model.
                    accepted = bool(
                        out["verified"] and equivalent and err > 1e-10 and err2 <= 0.95 * err and err2 <= 1e-7
                    )
                    base_meta.update(
                        bio_candidate="executed",
                        bio_family="MATH-001-01",
                        bio_relative_residual=err2,
                        equivalent=equivalent,
                        bio_verified=out["verified"],
                        accepted=accepted,
                        upgrade_scope="same stiffness equation; residual gate, not scientific model validation",
                    )
                    if accepted:
                        U[self.free] = candidate
                        base_meta["retained"] = "bio candidate"
                        base_meta["relative_residual"] = err2
                # optional research comparison must retain the original baseline on failure.
                except Exception as ex:  # noqa: BLE001 -- documented boundary above.
                    base_meta["bio_candidate"] = "blocked: " + str(ex)[:200]
        return U, base_meta

    def compute(
        self, F: "_sl_typing.Any", fl: "_sl_typing.Any", qs: "_sl_typing.Any", compare_bio: "bool" = False
    ) -> "_sl_typing.Any":
        U, solver = self.solve_vector(F, compare_bio)
        R = self.K @ U - F
        # Equilibrium about a fixed origin, with reaction components only at fixed DOFs.
        rf = np.zeros_like(R)
        rf[self.fixed] = R[self.fixed]
        f = (rf + F).reshape(-1, 6)
        force = f[:, :3].sum(axis=0)
        moment = (f[:, 3:] + np.cross(self.xyz, f[:, :3])).sum(axis=0)
        input_forces = F.reshape(-1, 6)
        reaction_forces = rf.reshape(-1, 6)
        force_scale = max(
            1.0,
            np.linalg.norm(input_forces[:, :3], axis=1).sum(),
            np.linalg.norm(reaction_forces[:, :3], axis=1).sum(),
        )
        moment_scale = max(
            1.0,
            np.linalg.norm(input_forces[:, 3:], axis=1).sum()
            + np.linalg.norm(np.cross(self.xyz, input_forces[:, :3]), axis=1).sum(),
            np.linalg.norm(reaction_forces[:, 3:], axis=1).sum()
            + np.linalg.norm(np.cross(self.xyz, reaction_forces[:, :3]), axis=1).sum(),
        )
        relf = norm(force) / force_scale
        relm = norm(moment) / moment_scale
        require(max(relf, relm) <= 1e-7, "Global force/moment equilibrium check failed")
        results = []
        for e, fe, q in zip(self.elements, fl, qs, strict=False):
            d = e.T @ U[e.dofs]
            end = e.k @ d - fe
            station = []
            # Displacement field in normalized coordinate t=x/L, exact for
            # constant distributed load and prismatic linear EB/Timoshenko frame.
            L = e.L
            E = e.material["E"]
            G = e.material["G"]
            A = e.section["A"]
            axial = np.array([d[0], d[6] - d[0] + q[0] * L**2 / (2 * E * A), -q[0] * L**2 / (2 * E * A), 0, 0])
            if e.kind == "truss":
                py = np.array([d[1], d[7] - d[1], 0, 0, 0])
                pz = np.array([d[2], d[8] - d[2], 0, 0, 0])
            else:
                py = np.array(
                    [
                        d[1],
                        d[5] * L,
                        -end[5] * L**2 / (2 * E * e.section["Iz"]),
                        end[1] * L**3 / (6 * E * e.section["Iz"]),
                        q[1] * L**4 / (24 * E * e.section["Iz"]),
                    ]
                )
                pz = np.array(
                    [
                        d[2],
                        -d[4] * L,
                        end[4] * L**2 / (2 * E * e.section["Iy"]),
                        end[2] * L**3 / (6 * E * e.section["Iy"]),
                        q[2] * L**4 / (24 * E * e.section["Iy"]),
                    ]
                )
                if self.theory == "timoshenko":
                    for coeff, v, kappa in [(py, 1, e.section["ky"]), (pz, 2, e.section["kz"])]:
                        coeff[1] -= end[v] * L / (G * A * kappa)
                        coeff[2] -= q[v] * L**2 / (2 * G * A * kappa)
            poly = [axial, py, pz]
            require(
                np.allclose([np.sum(v) for v in poly], d[6:9], rtol=1e-6, atol=1e-9),
                "Displacement field endpoint consistency failed",
            )
            squared = sum((np.convolve(v, v) for v in poly), np.zeros(9))
            deriv = np.trim_zeros(np.polynomial.polynomial.polyder(squared), "b")
            roots = np.polynomial.polynomial.polyroots(deriv) if len(deriv) > 1 else []
            critical = [0.0, 1.0] + [float(t.real) for t in roots if abs(t.imag) < 1e-7 and 0 < t.real < 1]

            def displacement(
                t: "_sl_typing.Any", *, e: "_sl_typing.Any" = e, poly: "_sl_typing.Any" = poly
            ) -> "_sl_typing.Any":
                return e.T[:3, :3].T @ np.array([np.polynomial.polynomial.polyval(t, v) for v in poly])

            peak_t = max(critical, key=lambda t: norm(displacement(t)))
            peak_disp = norm(displacement(peak_t))
            # Sample diagrams and explicitly include zero-shear extrema.
            ts = list(np.linspace(0, 1, 21)) + [peak_t]
            for v in (1, 2):
                if abs(q[v]) > 1e-14:
                    t = -end[v] / (q[v] * L)
                    if 0 < t < 1:
                        ts.append(float(t))
            ts = sorted(set(ts))
            stress_available = "cy" in e.section
            max_stress = 0.0
            for t in ts:
                x = t * L
                # Internal resultants on the positive-x cut of the left segment
                fcut = -end[:3] - q * x
                mcut = -end[3:6] + np.cross([x, 0, 0], end[:3]) + np.cross([x * x / 2, 0, 0], q)
                stress = abs(fcut[0]) / e.section["A"]
                if stress_available:
                    stress += (
                        abs(mcut[1]) * e.section["cz"] / e.section["Iy"]
                        + abs(mcut[2]) * e.section["cy"] / e.section["Iz"]
                    )
                max_stress = max(max_stress, stress)
                station.append(
                    {
                        "x_m": float(x),
                        "N": fcut[0],
                        "Vy": fcut[1],
                        "Vz": fcut[2],
                        "T": mcut[0],
                        "My": mcut[1],
                        "Mz": mcut[2],
                        "normal_stress_bound_pa": stress if stress_available or e.kind == "truss" else None,
                        "displacement_global_m": displacement(t),
                    }
                )
            # Check exact extrema of the axial-plus-biaxial normal stress bound:
            # each corner's signed normal stress is quadratic under uniform loading.
            if stress_available:
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        A = e.section["A"]
                        Iy = e.section["Iy"]
                        Iz = e.section["Iz"]
                        cy = e.section["cy"]
                        cz = e.section["cz"]
                        coeff = [
                            -end[0] / A + sz * (-end[4]) * cz / Iy + sy * (-end[5]) * cy / Iz,
                            -q[0] / A + sz * (-end[2]) * cz / Iy + sy * end[1] * cy / Iz,
                            sz * (-q[2] / 2) * cz / Iy + sy * (q[1] / 2) * cy / Iz,
                        ]
                        xx = [0.0, e.L]
                        if abs(coeff[2]) > 1e-20:
                            xcrit = -coeff[1] / (2 * coeff[2])
                            if 0 < xcrit < e.L:
                                xx.append(xcrit)
                        max_stress = max(max_stress, max(abs(coeff[0] + coeff[1] * x + coeff[2] * x * x) for x in xx))
            results.append(
                dict(
                    id=e.id,
                    kind=e.kind,
                    length_m=e.L,
                    local_end_actions=end,
                    local_displacements=d,
                    local_uniform_N_m=q,
                    stations=station,
                    normal_stress_bound_pa=max_stress if stress_available or e.kind == "truss" else None,
                    peak_translation_m=peak_disp,
                    peak_location_m=peak_t * L,
                )
            )
        dis = U.reshape(-1, 6)
        react = rf.reshape(-1, 6)
        mag = np.linalg.norm(dis[:, :3], axis=1)
        i = int(np.argmax(mag))
        peak = max(results, key=lambda e: e["peak_translation_m"])
        return plain(
            dict(
                displacements=[dict(node=n, values=dis[j], translation_m=mag[j]) for j, n in enumerate(self.ids)],
                reactions=[
                    dict(node=n, values=react[j]) for j, n in enumerate(self.ids) if any(self.model["nodes"][j]["fix"])
                ],
                members=results,
                summary=dict(
                    max_translation_m=peak["peak_translation_m"],
                    max_member=peak["id"],
                    max_location_m=peak["peak_location_m"],
                    max_nodal_translation_m=mag[i],
                    max_node=self.ids[i],
                    nodal_quadratic_energy_J=0.5 * U @ self.K @ U,
                    force_balance_N=force,
                    moment_balance_Nm=moment,
                    relative_force_error=relf,
                    relative_moment_error=relm,
                    max_normal_stress_pa=(
                        max([e["normal_stress_bound_pa"] or 0 for e in results])
                        if all(e["normal_stress_bound_pa"] is not None for e in results)
                        else None
                    ),
                ),
                solver=solver,
            )
        )

    def modal(self, count: "int" = 6, mass: "str" = "consistent") -> "_sl_typing.Any":
        integer(count, "mode count", 1, 20)
        require(mass in ("consistent", "lumped"), "unknown mass method")
        require(self.theory == "euler", "modal formulation only verified with Euler-Bernoulli stiffness")
        require(len(self.free) > 0, "No free DOFs for modal solution")
        M = self.M if mass == "consistent" else self.M_lumped
        Mf = M[np.ix_(self.free, self.free)]
        Kf = self.Kf
        # Modal projection onto positive eigenmass subspace then static condensation
        # for massless coordinates. This handles massless rotational axes explicitly.
        eig, Q = linalg.eigh(Mf)
        require(eig[-1] > 0, "No positive free mass")
        live = eig > max(1e-14, eig[-1] * 1e-14)
        dead = ~live
        require(not np.any(eig < -eig[-1] * 1e-10), "Negative mass eigenvalue")
        P = Q[:, live]
        D = Q[:, dead]
        if D.shape[1]:
            P = P - D @ linalg.solve(D.T @ Kf @ D, D.T @ Kf @ P, assume_a="pos")
        kc = P.T @ Kf @ P
        mc = P.T @ Mf @ P
        w, V = linalg.eigh(kc, mc)
        require(np.all(w > 0), "Nonpositive modal eigenvalue")
        result = []
        for i in range(min(count, len(w))):
            v = P @ V[:, i]
            res = norm(Kf @ v - w[i] * Mf @ v) / max(norm(Kf @ v), norm(w[i] * Mf @ v), 1e-12)
            require(res < 1e-6, "Modal residual exceeds tolerance")
            full = np.zeros(len(self.K))
            full[self.free] = v
            translations = full.reshape(-1, 6)[:, :3]
            s = np.max(np.linalg.norm(translations, axis=1))
            full /= s if s > 1e-12 else max(np.max(abs(full)), 1e-12)
            result.append(
                dict(
                    mode=i + 1,
                    frequency_hz=np.sqrt(w[i]) / (2 * np.pi),
                    period_s=2 * np.pi / np.sqrt(w[i]),
                    relative_residual=res,
                    shape=[dict(node=n, values=full.reshape(-1, 6)[j]) for j, n in enumerate(self.ids)],
                )
            )
        return plain(
            dict(
                mass=mass,
                modes=result,
                scope="undamped linear free vibration, EB frame; no seismic response-spectrum certification",
            )
        )

    def buckling(self, result: "_sl_typing.Any", count: "int" = 3) -> "_sl_typing.Any":
        integer(count, "buckling count", 1, 10)
        require(self.theory == "euler", "buckling only supports Euler-Bernoulli")
        require(
            len(self.free) > 0 and all(e.kind == "frame" for e in self.elements),
            "buckling requires active frame-only model",
        )
        Kg = np.zeros_like(self.K)
        for e, r in zip(self.elements, result["members"], strict=False):
            require(
                abs(r["local_uniform_N_m"][0]) * e.L
                < 1e-6 * max(1, abs(r["local_end_actions"][0]), abs(r["local_end_actions"][6])),
                "buckling requires approximately constant member axial force",
            )
            axial = (r["local_end_actions"][6] - r["local_end_actions"][0]) * 0.5  # positive tension
            Kg[np.ix_(e.dofs, e.dofs)] += e.T.T @ Frame3D._kg(axial, e.L) @ e.T
        G = Kg[np.ix_(self.free, self.free)]
        Gs = self.D[:, None] * G * self.D[None, :]
        L = linalg.cholesky(self.Ks, lower=True)
        A = linalg.solve_triangular(L, -Gs, lower=True)
        B = linalg.solve_triangular(L, A.T, lower=True).T
        vals, vecs = linalg.eigh((B + B.T) / 2)
        rows = []
        for i in reversed(range(len(vals))):
            if vals[i] <= 1e-12:
                continue
            factor = 1 / vals[i]
            u = self.D * linalg.solve_triangular(L.T, vecs[:, i], lower=False)
            res = norm(self.Kf @ u + factor * G @ u) / max(norm(self.Kf @ u), 1e-12)
            require(res < 1e-6, "Buckling residual exceeds tolerance")
            rows.append(dict(factor=factor, relative_residual=res))
            if len(rows) >= count:
                break
        return plain(
            dict(
                factors=rows,
                scope="linearized elastic bifurcation factors for proportional reference loads; not allowable strength or nonlinear collapse",
            )
        )


from kernels.structures.observability import observed


@observed("solve_model")
def solve_model(
    model: "_sl_typing.Any",
    theory: "str" = "euler",
    modal_count: "int" = 0,
    buckling_case: "_sl_typing.Any" = None,
    compare_bio: "bool" = False,
) -> "_sl_typing.Any":
    """Run validated linear frame analysis; optional comparisons never replace an invalid baseline."""
    integer(modal_count, "modal_count", 0, 20)
    require(type(compare_bio) is bool, "compare_bio must be boolean")
    sy = System(model, theory)
    m = sy.model
    loads = {c["id"]: sy.load_case(c) for c in m["cases"]}
    for co in m["combinations"]:
        F = np.zeros(len(sy.K))
        fl = [np.zeros(12) for _ in sy.elements]
        qs = [np.zeros(3) for _ in sy.elements]
        for k, fac in co["factors"].items():
            a, b, c = loads[k]
            F += fac * a
            for i in range(len(fl)):
                fl[i] += fac * b[i]
                qs[i] += fac * c[i]
        loads[co["id"]] = F, fl, qs
    results = {k: sy.compute(*v, compare_bio=compare_bio) for k, v in loads.items()}
    governing = max(results, key=lambda k: results[k]["summary"]["max_translation_m"])
    envelope = []
    for i, e in enumerate(sy.elements):
        records = [(c, results[c]["members"][i]) for c in results]
        st = [(c, r["normal_stress_bound_pa"]) for c, r in records if r["normal_stress_bound_pa"] is not None]
        env = {}
        for label in ("N", "Vy", "Vz", "T", "My", "Mz"):
            pairs = [(c, p[label]) for c, r in records for p in r["stations"]]
            mi = min(pairs, key=lambda x: x[1])
            ma = max(pairs, key=lambda x: x[1])
            env[label] = {"min": mi[1], "min_case": mi[0], "max": ma[1], "max_case": ma[0]}
        envelope.append(
            dict(
                member=e.id,
                station_resultant_envelopes=env,
                peak_normal_stress=max(st, key=lambda x: x[1])[1] if st else None,
                stress_case=max(st, key=lambda x: x[1])[0] if st else None,
            )
        )
    output = dict(
        product="Forma",
        version=__version__,
        model_name=m["name"],
        model_sha256=index_hash(m),
        units="SI",
        theory=theory,
        scope="Research analysis only; no construction/design-code certification",
        source_kernel="CFDE civil/frame3d.py::Frame3D._T, _kl, _kg, _ml",
        counts=dict(
            nodes=len(sy.ids),
            members=len(sy.elements),
            free_dofs=len(sy.free),
            inactive_truss_rotations=len(sy.inactive),
            cases=len(m["cases"]),
            combinations=len(m["combinations"]),
        ),
        results=results,
        governing_displacement_case=governing,
        member_envelope=envelope,
        member_mass_kg=sum(e.material["rho"] * e.section["A"] * e.L for e in sy.elements),
    )
    if modal_count:
        output["modal"] = sy.modal(modal_count)
    if buckling_case is not None:
        require(isinstance(buckling_case, str) and buckling_case in results, "Unknown buckling reference case")
        output["buckling"] = sy.buckling(results[buckling_case])
        output["buckling"]["reference_case"] = buckling_case
    return plain(output)
