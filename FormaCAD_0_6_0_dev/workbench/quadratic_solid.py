"""Ten-node tetrahedra for strength and heat: curved elements, stiffness, conduction, loads and stresses.

Units inside this module: mm, N, MPa and K. The material law and the equation solver are those of the product's
other solid models; only the element is new. Four Gauss points integrate a straight element exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .core import InputError, require
from .fea import _material
from .part_mesh import TetMesh, _project

EDGES = np.array([[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]])
A, B = (5 + 3 * math.sqrt(5)) / 20, (5 - math.sqrt(5)) / 20
GAUSS = np.array([[A if i == k else B for i in range(4)] for k in range(4)])  # barycentric places, weight 1/24 each
TRIANGLE = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
BLOCK = 3000


def shape(l: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shape functions and their derivatives along the last three barycentric coordinates."""
    corner = l * (2 * l - 1)
    middle = 4 * l[EDGES[:, 0]] * l[EDGES[:, 1]]
    d = np.zeros((10, 4))
    d[np.arange(4), np.arange(4)] = 4 * l - 1
    for k, (a, b) in enumerate(EDGES):
        d[4 + k, a], d[4 + k, b] = 4 * l[b], 4 * l[a]
    return np.r_[corner, middle], d[:, 1:] - d[:, :1]


N_GAUSS, D_GAUSS = (np.array(v) for v in zip(*(shape(l) for l in GAUSS), strict=True))
D_CORNER = np.array([shape(np.eye(4)[k])[1] for k in range(4)])


@dataclass
class SolidGrid:
    """Quadratic mesh of a part."""

    mesh: TetMesh
    nodes: np.ndarray
    elements: np.ndarray
    facets: np.ndarray  # corners and middle nodes of the outer triangles

    @property
    def corner_count(self) -> int:
        return len(self.mesh.nodes)

    def facet_nodes(self, names: list[str]) -> np.ndarray:
        """Outer triangles on the named faces."""
        rows = self.facets[np.isin(self.mesh.facet_face, self.mesh.numbers(names))]
        require(len(rows) > 0, f"No element lies on {', '.join(names)}")
        return rows


def quadratic(mesh: TetMesh) -> SolidGrid:
    """Middle nodes on every edge; on round faces they lie on the true surface."""
    pairs = np.sort(mesh.tets[:, EDGES].reshape(-1, 2), axis=1)
    unique, index = np.unique(pairs, axis=0, return_inverse=True)
    middle = (mesh.nodes[unique[:, 0]] + mesh.nodes[unique[:, 1]]) / 2
    straight = middle.copy()
    number_of = {tuple(p): i for i, p in enumerate(unique.tolist())}
    for pair, (k, a, b) in mesh.on_edge.items():
        q = mesh.edge_curves[k].Value((a + b) / 2)
        middle[number_of[pair]] = (q.X(), q.Y(), q.Z())
    done = {number_of[p] for p in mesh.on_edge}
    for f, k in zip(mesh.facets, mesh.facet_face, strict=True):
        if mesh.faces[k].geomType() == "PLANE":
            continue
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[0], f[2])):
            i = number_of[(min(a, b), max(a, b))]
            if i not in done:
                done.add(i)
                p = _project(mesh.faces[k], straight[i])
                if p is not None:
                    middle[i] = p
    offset = len(mesh.nodes)
    elements = np.hstack([mesh.tets, offset + index.reshape(-1, 6)])
    middle = _untangled(mesh, elements, middle, straight)
    facets = [
        [*f, *(offset + number_of[(min(a, b), max(a, b))] for a, b in ((f[0], f[1]), (f[1], f[2]), (f[0], f[2])))]
        for f in mesh.facets.tolist()
    ]
    return SolidGrid(mesh, np.vstack([mesh.nodes, middle]), elements, np.array(facets))


def _untangled(mesh: TetMesh, elements: np.ndarray, middle: np.ndarray, straight: np.ndarray) -> np.ndarray:
    """Straighten the edges of elements that a curved side would turn inside out."""
    offset = len(mesh.nodes)
    for _ in range(4):
        nodes = np.vstack([mesh.nodes, middle])
        x = nodes[elements]
        size = np.linalg.det(np.einsum("gni,enk->egik", np.concatenate([D_GAUSS, D_CORNER]), x))
        plain = 6 * np.abs(np.linalg.det(x[:, 1:4] - x[:, :1])) / 6
        bad = (size < 0.15 * plain[:, None]).any(axis=1)
        if not bad.any():
            return middle
        back = np.unique(elements[bad][:, 4:]) - offset
        middle = middle.copy()
        middle[back] = straight[back]
    return middle


def gradients(grid: SolidGrid, rows: slice) -> tuple[np.ndarray, np.ndarray]:
    """Derivatives of the shape functions in space (element, point, node, axis) and the weights in mm³."""
    x = grid.nodes[grid.elements[rows]]
    jacobian = np.einsum("gni,enk->egik", D_GAUSS, x)
    size = np.linalg.det(jacobian)
    require(bool((size > 0).all()), "An element is turned inside out; choose another element size")
    return np.einsum("egki,gni->egnk", np.linalg.inv(jacobian), D_GAUSS), size / 24


def _blocks(count: int):
    return (slice(s, min(s + BLOCK, count)) for s in range(0, count, BLOCK))


def stiffness(grid: SolidGrid, youngs_mpa: float, poisson: float) -> sparse.csr_matrix:
    """Linear elastic stiffness in N/mm."""
    _, mu, lam = _material(youngs_mpa, poisson)
    n, eye = 3 * len(grid.nodes), np.eye(3)
    total = sparse.csr_matrix((n, n))
    for rows in _blocks(len(grid.elements)):
        g, w = gradients(grid, rows)
        m = np.einsum("egai,egbj,eg->eaibj", g, g, w, optimize=True)
        k = lam * m + mu * m.transpose(0, 1, 4, 3, 2) + mu * np.einsum("eaibi,jk->eajbk", m, eye)
        dofs = (3 * grid.elements[rows][:, :, None] + np.arange(3)).reshape(len(m), 30)
        total = total + _assembled(dofs, k.reshape(len(m), 30, 30), n)
    return total


def conduction(grid: SolidGrid, conductivity: float) -> sparse.csr_matrix:
    """Heat conduction in W/K with the conductivity in W/(m K)."""
    n = len(grid.nodes)
    total = sparse.csr_matrix((n, n))
    for rows in _blocks(len(grid.elements)):
        g, w = gradients(grid, rows)
        total = total + _assembled(
            grid.elements[rows], conductivity / 1000 * np.einsum("egai,egbi,eg->eab", g, g, w, optimize=True), n
        )
    return total


def _assembled(dofs: np.ndarray, blocks: np.ndarray, n: int) -> sparse.csr_matrix:
    size = dofs.shape[1]
    return sparse.csr_matrix(
        (blocks.ravel(), (np.repeat(dofs, size, axis=1).ravel(), np.tile(dofs, (1, size)).ravel())), shape=(n, n)
    )


def volume_vector(grid: SolidGrid, values: np.ndarray | None = None) -> np.ndarray:
    """Integral of each shape function over the volume, times a nodal field if one is given."""
    out = np.zeros(len(grid.nodes))
    for rows in _blocks(len(grid.elements)):
        _, w = gradients(grid, rows)
        field = 1.0 if values is None else np.einsum("gn,en->eg", N_GAUSS, values[grid.elements[rows]])
        np.add.at(out, grid.elements[rows], np.einsum("gn,eg->en", N_GAUSS, w * field))
    return out


def surface_terms(grid: SolidGrid, facets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each point of the outer triangles: shape functions, outward area vector in mm² and place."""
    l = TRIANGLE
    pairs = ((0, 1), (1, 2), (0, 2))
    n = np.hstack([l * (2 * l - 1), np.column_stack([4 * l[:, a] * l[:, b] for a, b in pairs])])
    d = np.zeros((3, 6, 3))
    for q in range(3):
        d[q, np.arange(3), np.arange(3)] = 4 * l[q] - 1
        for k, (a, b) in enumerate(pairs):
            d[q, 3 + k, a], d[q, 3 + k, b] = 4 * l[q, b], 4 * l[q, a]
    x = grid.nodes[facets]
    along = np.einsum("qna,fni->fqai", d, x)
    area = np.cross(along[:, :, 1] - along[:, :, 0], along[:, :, 2] - along[:, :, 0]) / 6
    return n, area, np.einsum("qn,fni->fqi", n, x)


def surface_matrix(grid: SolidGrid, facets: np.ndarray, factor: float) -> sparse.csr_matrix:
    """Integral of products of shape functions on a surface; the 3-point rule is replaced by a finer one."""
    n, area, _ = _fine_surface(grid, facets)
    m = factor * np.einsum("qa,qb,fq->fab", n, n, area, optimize=True)
    return _assembled(facets, m, len(grid.nodes))


def _fine_surface(grid: SolidGrid, facets: np.ndarray):
    """Six points, exact for polynomials of degree four."""
    a, b = 0.445948490915965, 0.091576213509771
    points = [
        (1 - 2 * a, a, a),
        (a, 1 - 2 * a, a),
        (a, a, 1 - 2 * a),
        (1 - 2 * b, b, b),
        (b, 1 - 2 * b, b),
        (b, b, 1 - 2 * b),
    ]
    weight = np.array([0.223381589678011] * 3 + [0.109951743655322] * 3)
    l = np.array(points)
    pairs = ((0, 1), (1, 2), (0, 2))
    n = np.hstack([l * (2 * l - 1), np.column_stack([4 * l[:, p] * l[:, q] for p, q in pairs])])
    d = np.zeros((6, 6, 3))
    for q in range(6):
        d[q, np.arange(3), np.arange(3)] = 4 * l[q] - 1
        for k, (i, j) in enumerate(pairs):
            d[q, 3 + k, i], d[q, 3 + k, j] = 4 * l[q, j], 4 * l[q, i]
    x = grid.nodes[facets]
    along = np.einsum("qna,fni->fqai", d, x)
    area = (
        np.linalg.norm(np.cross(along[:, :, 1] - along[:, :, 0], along[:, :, 2] - along[:, :, 0]), axis=2) / 2 * weight
    )
    return n, area, np.einsum("qn,fni->fqi", n, x)


def stresses(
    grid: SolidGrid, youngs_mpa: float, poisson: float, u: np.ndarray, thermal_strain: np.ndarray | None
) -> np.ndarray:
    """Stress (xx, yy, zz, xy, yz, zx) in MPa at the four points of each element."""
    law, _, _ = _material(youngs_mpa, poisson)
    out = np.empty((len(grid.elements), 4, 6))
    field = u.reshape(-1, 3)
    for rows in _blocks(len(grid.elements)):
        g, _ = gradients(grid, rows)
        h = np.einsum("egnk,eni->egik", g, field[grid.elements[rows]])
        strain = np.stack(
            [
                h[..., 0, 0],
                h[..., 1, 1],
                h[..., 2, 2],
                h[..., 0, 1] + h[..., 1, 0],
                h[..., 1, 2] + h[..., 2, 1],
                h[..., 2, 0] + h[..., 0, 2],
            ],
            -1,
        )
        if thermal_strain is not None:
            strain[..., :3] -= np.einsum("gn,en->eg", N_GAUSS, thermal_strain[grid.elements[rows]])[..., None]
        out[rows] = strain @ law.T
    return out


# from the four points to the ten nodes: the linear field through the four points
_TO_NODES = np.vstack([np.eye(4), np.array([(np.eye(4)[a] + np.eye(4)[b]) / 2 for a, b in EDGES])]) @ np.linalg.inv(
    GAUSS
)


def at_nodes(grid: SolidGrid, values: np.ndarray) -> np.ndarray:
    """Smooth nodal field: mean of the neighbouring elements, weighted by their volume."""
    spread = np.einsum("ng,eg...->en...", _TO_NODES, values)
    weight = np.concatenate([gradients(grid, rows)[1].sum(axis=1) for rows in _blocks(len(grid.elements))])
    total, share = np.zeros((len(grid.nodes), *values.shape[2:])), np.zeros(len(grid.nodes))
    for k in range(10):
        np.add.at(total, grid.elements[:, k], spread[:, k] * weight.reshape(-1, *[1] * (values.ndim - 2)))
        np.add.at(share, grid.elements[:, k], weight)
    return total / share.reshape(-1, *[1] * (values.ndim - 2))


def von_mises(s: np.ndarray) -> np.ndarray:
    x, y, z, a, b, c = np.moveaxis(s, -1, 0)
    return np.sqrt(np.maximum(0, 0.5 * ((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2) + 3 * (a * a + b * b + c * c)))


# -- equations -----------------------------------------------------------------------------------
def linear_part(grid: SolidGrid, size: int) -> sparse.csr_matrix:
    """How the corner values fill the middle nodes; the coarse space of the equation solver."""
    n, c = len(grid.nodes), grid.corner_count
    ends = np.empty((n - c, 2), int)
    ends[grid.elements[:, 4:].ravel() - c] = grid.elements[:, EDGES].reshape(-1, 2)
    rows = np.r_[np.arange(c), np.repeat(np.arange(c, n), 2)]
    p = sparse.csr_matrix(
        (np.r_[np.ones(c), np.full(2 * (n - c), 0.5)], (rows, np.r_[np.arange(c), ends.ravel()])), shape=(n, c)
    )
    return sparse.kron(p, sparse.eye(size), format="csr") if size > 1 else p


def solve(a: sparse.spmatrix, b: np.ndarray, coarse: sparse.spmatrix, tolerance: float = 1e-9) -> np.ndarray:
    """Symmetric positive definite system: conjugate gradients with a coarse correction on the corner nodes."""
    from .scalable_solvers import solve_pcg

    a = a.tocsr()
    diagonal = a.diagonal()
    require(bool((diagonal > 0).all()), "The part can move freely; add a support")
    if not np.any(b):
        return np.zeros_like(b)
    result = solve_pcg(a, b, tolerance, 600, preconditioner=TwoLevel(a, coarse))
    require(
        result["status"] == "converged", "The equations did not converge. The part may move freely; check the supports."
    )
    return result["x"]


class TwoLevel:
    """Smoothing on all nodes and an exact solution on the corner nodes."""

    def __init__(self, a: sparse.csr_matrix, coarse: sparse.csr_matrix) -> None:
        self.a, self.p = a, coarse
        self.down = coarse.T.tocsr()
        self.d = 1 / a.diagonal()
        small = (self.down @ a @ coarse).tocsc()
        try:
            self.lu = splu(small, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        except RuntimeError as exc:
            raise InputError("The part can move freely; add a support") from exc
        x = np.random.default_rng(0).random(len(self.d))
        for _ in range(15):
            x = self.d * (a @ x)
            top = np.linalg.norm(x)
            x /= top
        self.top = 1.1 * top

    def _smooth(self, r: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Chebyshev steps on the upper part of the spectrum."""
        low, high = self.top / 10, self.top
        middle, half = (high + low) / 2, (high - low) / 2
        rest = r - self.a @ x if x.any() else r.copy()
        step = self.d * rest / middle
        rate = half / middle
        rho = rate
        for k in range(3):
            x = x + step
            if k == 2:
                break
            rest = rest - self.a @ step
            new = 1 / (2 / rate - rho)
            step = new * rho * step + 2 * new / half * self.d * rest
            rho = new
        return x

    def __call__(self, r: np.ndarray) -> np.ndarray:
        x = self._smooth(r, np.zeros_like(r))
        x = x + self.p @ self.lu.solve(self.down @ (r - self.a @ x))
        return self._smooth(r, x)
