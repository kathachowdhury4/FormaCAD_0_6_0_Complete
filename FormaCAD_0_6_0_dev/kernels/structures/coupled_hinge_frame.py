"""Small displacement frame with coupled generalized-force plastic connections.

Member-end DOFs are duplicated only where nonlinear links are specified.
An associative ellipsoidal return map includes the exact algorithmic tangent.
Load/displacement control and transactional cutbacks share one global solver.
"""

import typing as _sl_typing

import numpy as np
from scipy import linalg
from scipy.optimize import brentq
from kernels.structures.engine import System, plain
from kernels.structures.schema import require, num, vector, integer, items
from kernels.structures.second_order import get_case


def return_map(
    d: "_sl_typing.Any", K: "_sl_typing.Any", Q: "_sl_typing.Any", H: "_sl_typing.Any", old: "_sl_typing.Any"
) -> "tuple[_sl_typing.Any, ...]":
    p, a = old
    k = K / Q**2
    trial = k * (Q * d - p)
    r0 = 1 + H * a
    if np.linalg.norm(trial) <= r0 * (1 + 1e-12):
        return Q * trial, np.diag(K), (p.copy(), a), 0.0

    def y_at(lam: "_sl_typing.Any") -> "_sl_typing.Any":
        return trial / (1 + lam * k / (r0 + H * lam))

    def eq(lam: "_sl_typing.Any") -> "_sl_typing.Any":
        return np.linalg.norm(y_at(lam)) - r0 - H * lam

    hi = max(1e-15, (np.linalg.norm(trial) - r0) / max(np.min(k), H))
    for _ in range(120):
        if eq(hi) <= 0:
            break
        hi *= 2
    else:
        raise ValueError("Plastic return cannot bracket")
    lam = brentq(eq, 0, hi, xtol=max(1e-24, hi * 1e-14), rtol=1e-13)
    y = y_at(lam)
    r = np.linalg.norm(y)
    n = y / r
    # Differentiate backward Euler flow and yield consistency.
    J = np.block(
        [
            [np.diag(1 / k) + lam / r * (np.eye(len(k)) - np.outer(n, n)), n[:, None]],
            [n[None, :], np.array([[-H]])],
        ]
    )
    dy = linalg.solve(J, np.vstack([np.diag(Q), np.zeros((1, len(k)))]), assume_a="sym")[:-1]
    T = Q[:, None] * dy
    T = (T + T.T) / 2
    require(abs(r - r0 - H * lam) < 1e-8 * max(1.0, r), "Plastic consistency")
    return Q * y, T, (p + lam * n, a + lam), lam


def coupled_hinge_frame(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    hinges: "_sl_typing.Any",
    targets: "_sl_typing.Any",
    control: "str" = "load",
    monitor_node: "_sl_typing.Any" = None,
    monitor_dof: "int" = 2,
    ground_links: "_sl_typing.Any" = None,
    max_iterations: "int" = 40,
    max_cutbacks: "int" = 7,
    tolerance: "float | int" = 1e-8,
) -> "_sl_typing.Any":
    sy = System(model)
    require(all(e.kind == "frame" for e in sy.elements), "Frame-only model")
    nr = len(sy.K)
    rows = items(hinges, "hinges", 100)
    links = []
    splits = {}
    n = nr
    for h in rows:
        require(h["member"] in sy.el, "Unknown hinge member")
        e = sy.el[h["member"]]
        end = integer(h["end"], "end", 0, 1)
        ds = h["dofs"]
        require(
            isinstance(ds, list)
            and 2 <= len(ds) <= 6
            and len(set(ds)) == len(ds)
            and all(type(j) is int and 0 <= j <= 5 for j in ds),
            "Distinct end generalized coordinates",
        )
        indices = [6 * end + j for j in ds]
        K = np.array(vector(h["stiffness"], len(ds), "stiffness", 1e-4, 1e18))
        Q = np.array(vector(h["capacity"], len(ds), "capacity", 1e-4, 1e15))
        H = num(h.get("hardening_per_joule", 0), "hardening", 0, 1e4)
        for j in indices:
            require((e.id, j) not in splits, "Repeated member end coordinate")
            splits[e.id, j] = n
            n += 1
        links.append((e, end, indices, K, Q, H))
    require(n <= 720, "Augmented dense DOF budget")
    A = np.zeros((n, n))
    F0, fe, _ = get_case(sy, case)
    F = np.r_[F0, np.zeros(n - nr)]
    maps = []
    for e, f in zip(sy.elements, fe, strict=False):
        B = np.zeros((12, n))
        B[:, e.dofs] = e.T
        for d in range(12):
            if (e.id, d) in splits:
                B[d, :] = 0
                B[d, splits[e.id, d]] = 1
        A += B.T @ e.k @ B
        F[e.dofs] -= e.T.T @ f
        F += B.T @ f
        maps.append(B)
    springs = []
    for h in items(ground_links or [], "ground links", 500):
        require(h["node"] in sy.nd, "Unknown ground node")
        d = integer(h["dof"], "ground dof", 0, 5)
        ix = 6 * sy.nd[h["node"]] + d
        require(ix in sy.free, "Ground link on fixed coordinate")
        kind = h.get("kind", "compression")
        require(kind in ("compression", "tension", "linear"), "Unknown ground link")
        springs.append(
            (
                ix,
                kind,
                num(h["stiffness"], "ground stiffness", 1e-4, 1e18),
                num(h.get("gap", 0.0), "gap", 0, 1),
            )
        )
    Bm = []
    initial = A.copy()
    for e, end, ds, K, Q, H in links:
        B = np.zeros((len(ds), n))
        for j, d in enumerate(ds):
            B[j, e.dofs] = e.T[d]
            B[j, splits[e.id, d]] = -1
        Bm.append(B)
        initial += B.T @ (K[:, None] * B)
    for i, kind, k, g in springs:
        initial[i, i] += k
    free = np.r_[sy.free, np.arange(nr, n)]
    require(len(free) > 0 and np.all(initial.diagonal()[free] > 0), "Inactive augmented coordinates")
    D = 1 / np.sqrt(initial.diagonal()[free])
    f = D * F[free]
    fs = max(1.0, np.linalg.norm(f))
    require(np.linalg.norm(f) > 0, "Zero reference load")
    tol = num(tolerance, "relative tolerance", 1e-11, 1e-5)
    mi = integer(max_iterations, "iterations", 3, 150)
    mc = integer(max_cutbacks, "cutbacks", 0, 10)
    require(control in ("load", "displacement"), "Unknown control")
    q = None
    if control == "displacement":
        require(monitor_node in sy.nd, "Unknown monitor node")
        q = 6 * sy.nd[monitor_node] + integer(monitor_dof, "monitor DOF", 0, 5)
        require(q in free, "Monitor restrained")
        jp = int(np.flatnonzero(free == q)[0])
        v = np.zeros(len(free))
        v[jp] = 1
    require(isinstance(targets, list) and 1 <= len(targets) <= 1000, "Target count")
    targets = vector(targets, len(targets), "targets", -100, 100)
    u = np.zeros(n)
    state = [(np.zeros(len(x[2])), 0.0) for x in links]
    lam = 0.0
    previous = 0.0
    history = []
    cutbacks = 0

    def calc(w: "_sl_typing.Any", old: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        R = A @ w
        Kt = A.copy()
        st = []
        out = []
        ground = []
        for (e, end, ds, K, Q, H), B, o in zip(links, Bm, old, strict=False):
            d = B @ w
            force, T, s, inc = return_map(d, K, Q, H, o)
            R += B.T @ force
            Kt += B.T @ T @ B
            st.append(s)
            out.append(
                {
                    "member": e.id,
                    "end": end,
                    "local_dofs": [j % 6 for j in ds],
                    "deformation": d,
                    "force": force,
                    "plastic_energy_J": s[1],
                    "yield_radius": 1 + H * s[1],
                    "yield_ratio": np.linalg.norm(force / Q) / (1 + H * s[1]),
                }
            )
        for i, kind, k, g in springs:
            z = w[i]
            delta = z if kind == "linear" else min(0.0, z + g) if kind == "compression" else max(0.0, z - g)
            active = kind == "linear" or delta != 0
            R[i] += k * delta
            Kt[i, i] += k if active else 0.0
            ground.append({"node": sy.ids[i // 6], "dof": i % 6, "active": active, "reaction": -k * delta})
        return R, Kt, st, out, ground

    def attempt(target: "_sl_typing.Any") -> "None | tuple[_sl_typing.Any, ...]":
        w = u.copy()
        l = target if control == "load" else lam
        if q is not None:
            w[q] = target

        def merit(R: "_sl_typing.Any", w: "_sl_typing.Any", l: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
            res = D * (l * F - R)[free]
            err = np.linalg.norm(res) / max(fs, abs(l) * fs)
            c = 0 if q is None else abs(w[q] - target) / max(0.001, abs(target))
            return err, c, res

        for iteration in range(mi):
            R, Kt, st, detail, ground = calc(w, state)
            err, c, res = merit(R, w, l)
            if err <= tol and c <= tol:
                return w, l, st, detail, ground, err, c, iteration + 1, R
            S = D[:, None] * Kt[np.ix_(free, free)] * D
            try:
                if q is None:
                    dw = linalg.solve(S, res, assume_a="sym")
                    dl = 0.0
                else:
                    # Monitor equation normalized by its displacement scale D[jp].
                    other = np.arange(len(free)) != jp
                    J = np.column_stack([S[:, other], -f])
                    x = linalg.solve(J, res)
                    dw = np.zeros(len(free))
                    dw[other] = x[:-1]
                    dl = x[-1]
            except linalg.LinAlgError:
                return None
            for j in range(15):
                a = 2.0**-j
                trial = w.copy()
                trial[free] += a * D * dw
                ll = l + a * dl
                rr = calc(trial, state)[0]
                ee, cc, _ = merit(rr, trial, ll)
                if ee + cc < err + c:
                    w = trial
                    l = ll
                    break
            else:
                return None
        return None

    def proceed(target: "_sl_typing.Any", depth: "int | float" = 0) -> "None":
        nonlocal u, lam, state, previous, cutbacks
        require(len(history) < 4000, "Committed step budget exceeded")
        result = attempt(target)
        if result is None:
            require(depth < mc and abs(target - previous) > 1e-12, "Nonlinear path did not converge or mechanism")
            cutbacks += 1
            proceed((previous + target) / 2, depth + 1)
            proceed(target, depth + 1)
            return
        u, lam, state, detail, ground, err, c, it, R = result
        previous = target
        recovery = [
            {"member": e.id, "local_end_actions": e.k @ (B @ u) - lam * f0}
            for e, B, f0 in zip(sy.elements, maps, fe, strict=False)
        ]
        history.append(
            {
                "target": target,
                "load_factor": lam,
                "displacements": u[:nr].reshape(-1, 6),
                "member_actions": recovery,
                "hinges": detail,
                "ground_links": ground,
                "fixed_reactions": (R[:nr] - lam * F[:nr]).reshape(-1, 6),
                "relative_equilibrium": err,
                "control_error": c,
                "iterations": it,
                "cutback_level": depth,
            }
        )

    for target in targets:
        proceed(target)
    return plain(
        {
            "node_ids": sy.ids,
            "history": history,
            "cutbacks": cutbacks,
            "scope": "Small displacement elastic frame with associative coupled generalized end hinges and unilateral ground springs; no geometric instability, fracture or code qualification.",
        }
    )
