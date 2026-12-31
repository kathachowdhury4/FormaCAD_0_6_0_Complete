"""Built-in 3D steady incompressible RANS solver on a Cartesian MAC grid with immersed (penalised) solids.

* Staggered grid: pressure at cells, velocity components on faces. Momentum and continuity are assembled into one
  sparse system and solved directly at every Picard iteration, so discrete mass conservation is exact.
* Convection: first-order upwind (robust screening). Diffusion: central, with an algebraic mixing-length eddy
  viscosity nu_t = (kappa d)^2 |S| (d = distance to the nearest wall or solid, capped at 0.09 x half-height).
* Solids: Brinkman penalisation chi/eta u on faces inside the body (from the client's CAD voxels or the reduced
  block). Body force = sum of the penalisation force (momentum exchange).
* Boundaries: velocity inlet (x = 0), pressure outlet (x = L, p = 0), lateral walls no-slip (internal flow) or slip
  (external flow).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spl
from scipy.ndimage import distance_transform_edt

from kernels.engineering.flow_core.errors import ConvergenceError, InputDataError

KAPPA = 0.41


@dataclass
class Grid3D:
    L: tuple[float, float, float]
    n: tuple[int, int, int]
    solid: np.ndarray | None = None  # bool (nx, ny, nz)

    def __post_init__(self) -> None:
        if min(self.n) < 2 or min(self.L) <= 0:
            raise InputDataError("3D grid needs at least 2 cells and positive lengths per direction")
        self.h = tuple(Li / ni for Li, ni in zip(self.L, self.n))
        if self.solid is None:
            self.solid = np.zeros(self.n, bool)


@dataclass
class Flow3D:
    grid: Grid3D
    nu: float
    U_in: float
    walls: str = "noslip"  # lateral boundaries: "noslip" (internal) or "slip" (external)
    turbulence: bool = True
    eta: float | None = None
    u: list[np.ndarray] = field(default_factory=list)
    p: np.ndarray | None = None
    nut: np.ndarray | None = None
    info: dict = field(default_factory=dict)


def _face_shape(n: tuple[int, int, int], c: int) -> tuple[int, int, int]:
    s = list(n)
    s[c] += 1
    return tuple(s)


def _offsets(n: tuple[int, int, int]) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    shapes = [_face_shape(n, c) for c in range(3)]
    sizes = [int(np.prod(s)) for s in shapes]
    off = np.cumsum([0] + sizes)
    return shapes, off


def _solid_faces(solid: np.ndarray, c: int) -> np.ndarray:
    """Face is solid when either adjacent cell is solid (boundary faces take the single adjacent cell)."""
    pad = [(0, 0)] * 3
    pad[c] = (1, 1)
    s = np.pad(solid, pad, mode="edge")
    lo = [slice(None)] * 3
    hi = [slice(None)] * 3
    lo[c] = slice(0, -1)
    hi[c] = slice(1, None)
    return s[tuple(lo)] | s[tuple(hi)]


def wall_distance(solid: np.ndarray, h: tuple[float, float, float], walls: str) -> np.ndarray:
    fluid = ~solid
    if walls == "noslip":
        fluid = np.pad(fluid, [(0, 0), (1, 1), (1, 1)], constant_values=False)
        d = distance_transform_edt(fluid, sampling=h)[:, 1:-1, 1:-1]
    else:
        d = distance_transform_edt(fluid, sampling=h) if solid.any() else np.full(solid.shape, np.inf)
    return d


def _cell_velocity(u: list[np.ndarray]) -> np.ndarray:
    return np.stack(
        [0.5 * (u[0][1:] + u[0][:-1]), 0.5 * (u[1][:, 1:] + u[1][:, :-1]), 0.5 * (u[2][:, :, 1:] + u[2][:, :, :-1])]
    )


def _eddy_viscosity(u: list[np.ndarray], g: Grid3D, d: np.ndarray, walls: str) -> np.ndarray:
    uc = _cell_velocity(u)
    S2 = np.zeros(g.n)
    grads = [[np.gradient(uc[i], g.h[j], axis=j) for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(3):
            S2 += 0.5 * (grads[i][j] + grads[j][i]) ** 2
    cap = 0.09 * 0.5 * min(g.L[1], g.L[2])
    lm = KAPPA * np.minimum(d, cap / KAPPA)
    nut = lm**2 * np.sqrt(2 * S2)
    nut[g.solid] = 0.0
    return nut


def assemble(f: Flow3D, adv: list[np.ndarray], nut: np.ndarray) -> tuple[sps.csr_matrix, np.ndarray]:
    g = f.grid
    nx, ny, nz = g.n
    shapes, off = _offsets(g.n)
    npress = nx * ny * nz
    N = off[-1] + npress
    pid = lambda i, j, k: off[3] + (i * ny + j) * nz + k  # noqa: E731
    rows, cols, vals = [], [], []
    rhs = np.zeros(N)
    eta = f.eta or 1e-4 * min(g.h) / max(f.U_in, 1e-9)
    nu_cell = f.nu + nut

    def add(r: np.ndarray, c_: np.ndarray, v: np.ndarray) -> None:
        rows.append(r)
        cols.append(c_)
        vals.append(v)

    for c in range(3):
        sh = shapes[c]
        idx = np.arange(int(np.prod(sh))).reshape(sh) + off[c]
        I, J, K = np.meshgrid(*[np.arange(s) for s in sh], indexing="ij")
        I, J, K = I.ravel(), J.ravel(), K.ravel()
        P = idx[I, J, K]
        pos = np.stack([I, J, K])
        normal_bnd = (pos[c] == 0) | (pos[c] == sh[c] - 1)
        # boundary-normal faces
        if c == 0:
            inlet = pos[0] == 0
            add(P[inlet], P[inlet], np.ones(inlet.sum()))
            rhs[P[inlet]] = f.U_in
            interior = ~inlet
        else:
            add(P[normal_bnd], P[normal_bnd], np.ones(normal_bnd.sum()))  # no flow through lateral walls
            interior = ~normal_bnd
        Pi = P[interior]
        pi = pos[:, interior]
        diag = np.zeros(Pi.size)
        # eddy + molecular viscosity at the face: mean of adjacent cells
        cl = pi.copy()
        cl[c] = np.clip(cl[c] - 1, 0, g.n[c] - 1)
        cr = pi.copy()
        cr[c] = np.clip(cr[c], 0, g.n[c] - 1)
        nu_f = 0.5 * (nu_cell[cl[0], cl[1], cl[2]] + nu_cell[cr[0], cr[1], cr[2]])
        a_here = adv[c][tuple(pi)]
        for d in range(3):
            h2 = g.h[d] ** 2
            for sgn in (-1, 1):
                q = pi.copy()
                q[d] = q[d] + sgn
                inside = (q[d] >= 0) & (q[d] < sh[d])
                coef = nu_f / h2
                # upwind convection: |a|/h (u_P - u_upwind), upwind = side the flow comes from
                a_d = a_here if d == c else _adv_at(adv, d, c, pi)
                up = (a_d > 0) if sgn == -1 else (a_d < 0)
                conv = np.where(up, np.abs(a_d) / g.h[d], 0.0)
                coef_tot = coef + conv
                diag += coef_tot
                if inside.any():
                    qn = idx[q[0][inside], q[1][inside], q[2][inside]]
                    add(Pi[inside], qn, -coef_tot[inside])
                out = ~inside
                if out.any():
                    # tangential neighbour outside the domain: ghost value by boundary type
                    if d == 0:
                        if sgn == -1:  # inlet: tangential velocity 0 -> ghost = -u
                            diag[out] += coef_tot[out]
                        else:  # pressure outlet: zero gradient -> ghost = u
                            diag[out] -= coef_tot[out]
                    else:
                        if f.walls == "noslip":
                            diag[out] += coef_tot[out]
                        else:
                            diag[out] -= coef_tot[out]
        # pressure gradient (p_hi - p_lo)/h_c
        lo = pi.copy()
        lo[c] -= 1
        hi = pi.copy()
        has_lo = lo[c] >= 0
        has_hi = hi[c] < g.n[c]
        if has_hi.any():
            add(Pi[has_hi], pid(hi[0][has_hi], hi[1][has_hi], hi[2][has_hi]), np.full(has_hi.sum(), 1 / g.h[c]))
        if has_lo.any():
            add(Pi[has_lo], pid(lo[0][has_lo], lo[1][has_lo], lo[2][has_lo]), np.full(has_lo.sum(), -1 / g.h[c]))
        # outlet faces (c=0, i=nx): p_outside = 0 -> nothing to add
        chi = _solid_faces(g.solid, c)[tuple(pi)]
        diag += chi / eta
        add(Pi, Pi, diag)
    # continuity
    I, J, K = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    I, J, K = I.ravel(), J.ravel(), K.ravel()
    Pc = pid(I, J, K)
    for c in range(3):
        sh = shapes[c]
        hi = [I, J, K]
        hi = [a.copy() for a in hi]
        hi[c] = hi[c] + 1
        lo = [I, J, K]
        add(Pc, off[c] + (hi[0] * sh[1] + hi[1]) * sh[2] + hi[2], np.full(Pc.size, 1 / g.h[c]))
        add(Pc, off[c] + (lo[0] * sh[1] + lo[1]) * sh[2] + lo[2], np.full(Pc.size, -1 / g.h[c]))
    A = sps.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsr()
    return A, rhs


def _adv_at(adv: list[np.ndarray], d: int, c: int, pi: np.ndarray) -> np.ndarray:
    """Velocity component d interpolated to the c-face locations pi (mean of the 4 surrounding d-faces)."""
    a = adv[d]
    sh = a.shape
    acc = np.zeros(pi.shape[1])
    for dc in (-1, 0):
        for dd in (0, 1):
            q = pi.copy()
            q[c] = np.clip(q[c] + dc, 0, sh[c] - 1)
            q[d] = np.clip(q[d] + dd, 0, sh[d] - 1)
            acc += a[q[0], q[1], q[2]]
    return acc / 4


def operators(g: Grid3D) -> tuple[sps.csr_matrix, sps.csr_matrix, np.ndarray]:
    """Discrete divergence D (cells x faces) and gradient G (faces x cells) on the MAC grid, and the mask of faces
    whose velocity is free to be corrected (all except the inlet and the lateral-wall normal faces).
    The outlet uses p = 0 outside the domain, so D G is non-singular."""
    nx, ny, nz = g.n
    shapes, off = _offsets(g.n)
    nf = off[3]
    ncell = nx * ny * nz
    cell = np.arange(ncell).reshape(g.n)
    Dr, Dc, Dv, Gr, Gc, Gv = [], [], [], [], [], []
    free = np.zeros(nf, bool)
    for c in range(3):
        sh = shapes[c]
        fid = np.arange(int(np.prod(sh))).reshape(sh) + off[c]
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[c] = slice(0, -1)
        hi[c] = slice(1, None)
        Dr += [cell.ravel(), cell.ravel()]
        Dc += [fid[tuple(hi)].ravel(), fid[tuple(lo)].ravel()]
        Dv += [np.full(ncell, 1 / g.h[c]), np.full(ncell, -1 / g.h[c])]
        # gradient on interior faces: (p_hi - p_lo)/h
        inner = [slice(None)] * 3
        inner[c] = slice(1, -1)
        fi = fid[tuple(inner)].ravel()
        Gr += [fi, fi]
        Gc += [cell[tuple(hi)].ravel(), cell[tuple(lo)].ravel()]
        Gv += [np.full(fi.size, 1 / g.h[c]), np.full(fi.size, -1 / g.h[c])]
        fr = np.zeros(sh, bool)
        fr[tuple(inner)] = True
        if c == 0:  # outlet faces: (0 - p_last)/h
            last = [slice(None)] * 3
            last[0] = -1
            fo = fid[tuple(last)].ravel()
            Gr.append(fo)
            Gc.append(cell[tuple(last)].ravel())
            Gv.append(np.full(fo.size, -1 / g.h[0]))
            fr[-1] = True
        free[off[c] : off[c + 1]] = fr.ravel()
    D = sps.coo_matrix((np.concatenate(Dv), (np.concatenate(Dr), np.concatenate(Dc))), shape=(ncell, nf)).tocsr()
    G = sps.coo_matrix((np.concatenate(Gv), (np.concatenate(Gr), np.concatenate(Gc))), shape=(nf, ncell)).tocsr()
    return D, G, free


def _momentum_system(f: Flow3D, adv: list[np.ndarray], nut: np.ndarray, dt: float) -> tuple[sps.csr_matrix, np.ndarray]:
    """Velocity block of the coupled system plus 1/dt on the free faces (pressure columns dropped)."""
    A, rhs = assemble(f, adv, nut)
    g = f.grid
    nf = _offsets(g.n)[1][3]
    return A[:nf, :nf].tocsr(), rhs[:nf]


def solve_flow(f: Flow3D, max_iter: int = 400, tol: float = 1e-6, cfl: float = 4.0, rebuild: int = 5) -> Flow3D:
    """Pseudo-time incremental pressure projection to steady state (exactly divergence-free every step)."""
    g = f.grid
    shapes, off = _offsets(g.n)
    D, G, free = operators(g)
    lap = (D[:, free] @ G[free]).tocsc()
    lu = spl.splu(lap)
    u = np.concatenate([np.zeros(int(np.prod(s))) for s in shapes])
    u[off[0] : off[1]] = f.U_in
    fields = lambda vec: [vec[off[c] : off[c + 1]].reshape(shapes[c]) for c in range(3)]  # noqa: E731
    u = _project(u, D, G, free, lu)[0]
    p = np.zeros(int(np.prod(g.n)))
    d = wall_distance(g.solid, g.h, f.walls)
    nut = np.zeros(g.n)
    dt = cfl * min(g.h) / max(f.U_in, 1e-12)
    change = np.inf
    Avv = rhs0 = None
    for it in range(max_iter):
        if it % rebuild == 0:
            uf = fields(u)
            if f.turbulence and it:
                nut = 0.5 * nut + 0.5 * _eddy_viscosity(uf, g, d, f.walls)
            Avv, rhs0 = _momentum_system(f, uf, nut, dt)
            Avv = (Avv + sps.diags(np.where(free, 1.0 / dt, 0.0))).tocsc()
            dinv = 1.0 / Avv.diagonal()
            M = spl.LinearOperator(Avv.shape, lambda r, dinv=dinv: dinv * r)  # Jacobi: matrix is diag. dominant
        rhs = rhs0 + np.where(free, u / dt, 0.0) - np.where(free, G @ p, 0.0)
        ustar, info = spl.bicgstab(Avv, rhs, x0=u, rtol=1e-11, atol=0.0, M=M, maxiter=200)
        if info != 0 or not np.all(np.isfinite(ustar)):  # fall back to a direct solve
            try:
                ustar = spl.spsolve(Avv, rhs)
            except (RuntimeError, ValueError) as e:
                raise ConvergenceError("momentum solve failed", context={"iteration": it}) from e
        unew, phi = _project(ustar, D, G, free, lu)
        p = p + phi / dt
        change = float(np.abs(unew - u).max()) / max(f.U_in, 1e-12)
        u = unew
        if not np.all(np.isfinite(u)):
            raise ConvergenceError("3D flow diverged", context={"iteration": it})
        if change < tol * dt * f.U_in / min(g.h) and it > 5:
            break
    f.u = fields(u)
    f.p = p.reshape(g.n)
    f.nut = nut
    f.info = {"iterations": it + 1, "last_change": change, "divergence": divergence(f)}
    return f


def _project(
    ustar: np.ndarray, D: sps.csr_matrix, G: sps.csr_matrix, free: np.ndarray, lu: spl.SuperLU
) -> tuple[np.ndarray, np.ndarray]:
    """Solve D (u* - G_free phi) = 0 for phi and correct the free faces: the result is exactly divergence-free.
    (phi = dt * pressure increment.)"""
    phi = lu.solve(D @ ustar)
    u = ustar.copy()
    u[free] -= (G @ phi)[free]
    return u, phi


def divergence(f: Flow3D) -> float:
    g = f.grid
    div = sum(np.diff(f.u[c], axis=c) / g.h[c] for c in range(3))
    return float(np.abs(div).max() / max(f.U_in / min(g.h), 1e-30))


def body_force(f: Flow3D, rho: float = 1.0) -> np.ndarray:
    """Force of the fluid on the penalised body (momentum exchange): rho sum chi/eta u dV per component."""
    g = f.grid
    eta = f.eta or 1e-4 * min(g.h) / max(f.U_in, 1e-9)
    dV = float(np.prod(g.h))
    return np.array([rho * float((_solid_faces(g.solid, c) * f.u[c]).sum()) / eta * dV for c in range(3)])


def flux(f: Flow3D, x_index: int) -> float:
    g = f.grid
    return float(f.u[0][x_index].sum() * g.h[1] * g.h[2])


def mean_pressure(f: Flow3D, x_cell: int) -> float:
    fluid = ~f.grid.solid[x_cell]
    return float(f.p[x_cell][fluid].mean())
