"""Conservative nonmatching interface transfer by point projection to structural
triangular faces. Explicit force and moment reconciliation. Linear FE coupling
with exact tied displacements between independently assembled subdomains."""

import typing as _sl_typing

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from kernels.structures.schema import require, num, integer, vector, items, indexed
from kernels.structures.engine import plain


def triangle_projection(q: "_sl_typing.Any", P: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
    a, b, c = P
    A = np.column_stack((b - a, c - a))
    require(np.linalg.matrix_rank(A) == 2, "Degenerate triangle")
    t = np.linalg.lstsq(A, q - a, rcond=None)[0]
    bary = np.r_[1 - t.sum(), t]
    projected = bary @ P
    return bary, projected, np.linalg.norm(projected - q)


def transfer_interface(
    nodes: "_sl_typing.Any",
    triangles: "_sl_typing.Any",
    samples: "_sl_typing.Any",
    tolerance: "float | int" = 1e-5,
    conserve_moment: "bool" = True,
) -> "_sl_typing.Any":
    nd = indexed(items(nodes, "structural nodes", 10000, 3), "node")
    ids = list(nd)
    ix = {k: i for i, k in enumerate(ids)}
    X = np.array([vector(v["xyz"], 3, "xyz") for v in nd.values()])
    faces = []
    for r in indexed(items(triangles, "triangles", 20000, 1), "face").values():
        ks = r["nodes"]
        require(len(ks) == 3 and len(set(ks)) == 3 and set(ks) <= set(nd), "Bad face")
        a = [ix[k] for k in ks]
        P = X[a]
        normal = np.cross(P[1] - P[0], P[2] - P[0])
        require(np.linalg.norm(normal) > 1e-12, "Degenerate triangle")
        faces.append((r["id"], a, P, normal / np.linalg.norm(normal)))
    tol = num(tolerance, "max projection distance", 1e-10, 1.0)
    require(type(conserve_moment) is bool, "Moment flag")
    ss = items(samples, "quadrature samples", 20000, 1)
    require(len(ss) * len(faces) <= 2e6, "Brute-force interface bound")
    F = np.zeros_like(X)
    M = np.zeros_like(X)
    exactF = np.zeros(3)
    exactM = np.zeros(3)
    trace = []
    for r in ss:
        q = np.array(vector(r["xyz"], 3, "source xyz"))
        force = np.array(vector(r["force"], 3, "integrated source force", -1e15, 1e15))
        best = None
        for name, a, P, _n in faces:
            b, x, d = triangle_projection(q, P)
            if np.min(b) >= -1e-9 and d <= tol and (best is None or d < best[0]):
                best = (d, b, x, a, name)
        require(best is not None, "Source quadrature point not covered by structural surface")
        d, b, x, a, name = best
        F[a] += b[:, None] * force
        couple = np.cross(q - x, force)
        if conserve_moment:
            M[a] += b[:, None] * couple
        exactF += force
        exactM += np.cross(q, force)
        trace.append({"face": name, "barycentric": b, "projection_distance_m": d})
    return plain(
        {
            "nodes": [{"id": k, "force_N": F[i], "couple_Nm": M[i]} for i, k in enumerate(ids)],
            "source_force_N": exactF,
            "source_moment_Nm": exactM,
            "force_error_N": F.sum(0) - exactF,
            "moment_error_Nm": np.cross(X, F).sum(0) + M.sum(0) - exactM,
            "trace": trace,
            "scope": "Point-resultant projection onto triangles. Residual eccentricity couple requires rotational DOFs or explicit force-couple realization. No fluid interpolation outside covered interface",
        }
    )


def coupled_linear(subdomains: "_sl_typing.Any", ties: "_sl_typing.Any") -> "_sl_typing.Any":
    """Assemble independent SPD linear subdomains plus linear multipoint compatibility.
    Each subdomain provides K, load and fixed coordinates; IDs are local tuple refs."""
    from scipy import linalg

    domains = indexed(items(subdomains, "subdomains", 20, 2), "domain")
    Kblocks = []
    loads = []
    fixed = []
    offsets = {}
    total = 0
    for id, r in domains.items():
        n = len(r["K"])
        require(1 <= n <= 1000, "Domain bound")
        A = np.array([vector(v, n, "stiffness", -1e16, 1e16) for v in r["K"]])
        require(np.allclose(A, A.T, atol=1e-9, rtol=1e-10), "Symmetric domain matrix required")
        require(np.linalg.eigvalsh(A)[0] >= -1e-9 * max(1, np.linalg.norm(A, 2)), "Domain stiffness not PSD")
        offsets[id] = (total, n)
        Kblocks.append(sparse.csr_matrix(A))
        loads.extend(vector(r["load"], n, "load"))
        for j in r.get("fixed", []):
            fixed.append(total + integer(j, "fixed", 0, n - 1))
        total += n
    require(total <= 2500, "Coupled system bound")
    K = sparse.block_diag(Kblocks, format="csr")
    F = np.array(loads)
    C = []
    rhs = []
    for j in fixed:
        z = np.zeros(total)
        z[j] = 1
        C.append(z)
        rhs.append(0.0)
    for tie in items(ties, "ties", 2000, 1):
        z = np.zeros(total)
        for r in items(tie["terms"], "tie terms", 100, 2):
            off, n = offsets[r["domain"]]
            i = integer(r["dof"], "coordinate", 0, n - 1)
            z[off + i] += num(r["coefficient"], "coefficient", -1e9, 1e9)
        require(np.linalg.norm(z) > 0, "Empty constraint")
        C.append(z)
        rhs.append(num(tie.get("value", 0), "constraint value"))
    C = np.array(C)
    d = np.array(rhs)
    require(np.linalg.matrix_rank(C) == len(C), "Dependent coupling constraints")
    # Nullspace stability check bounded by the system limit.
    Q = linalg.null_space(C)
    require(Q.shape[1] and np.linalg.eigvalsh(Q.T @ (K @ Q))[0] > 1e-12, "Coupled structure unstable")
    A = sparse.bmat([[K, sparse.csr_matrix(C.T)], [sparse.csr_matrix(C), None]], format="csc")
    z = spsolve(A, np.r_[F, d])
    u = z[:total]
    lm = z[total:]
    require(
        np.isfinite(z).all()
        and np.linalg.norm(K @ u + C.T @ lm - F) < 1e-7 * max(1, np.linalg.norm(F))
        and np.linalg.norm(C @ u - d) < 1e-8,
        "Coupled residual failure",
    )
    return plain(
        {
            "domains": [
                {"id": k, "displacement": u[o : o + n], "constraint_reaction": (-C.T @ lm)[o : o + n]}
                for k, (o, n) in offsets.items()
            ],
            "constraint_multipliers": -lm,
            "scope": "Exact linear multipoint coupling of explicitly provided discrete stiffness matrices; callers establish dimensional and kinematic compatibility",
        }
    )
