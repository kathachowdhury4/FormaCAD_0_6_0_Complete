"""Geometry-agnostic finite-volume meshes for line_1d, plane_2d, volume_3d and network.

Every mesh is reduced to the same face-based description so one conservative
operator serves all four registry geometries:

    cells:  volume V[i], centre X[i, :]
    faces:  owner L[f], neighbour R[f], area A[f], centre distance d[f],
            face centre XF[f, :], unit direction index / sign for advection
    bfaces: owner B[b], area AB[b], distance dB[b] (cell centre -> face),
            face centre XB[b, :], outward-normal axis/sign, tag

Box meshes are cell-centred on [0, 1]^d. The network is a three-edge star
(metric graph) with a shared junction node and Dirichlet/Neumann leaves; its
coordinate columns are (s = distance from junction, edge weight w_e, edge
index). Kirchhoff flux balance at the junction is enforced by construction
because the junction is a single control volume.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

GEOMETRIES = {"line_1d": 1, "plane_2d": 2, "volume_3d": 3, "network": 1}


@dataclass
class Mesh:
    geometry: str
    dim: int  # number of differentiable coordinates
    V: np.ndarray
    X: np.ndarray
    L: np.ndarray
    R: np.ndarray
    A: np.ndarray
    d: np.ndarray
    XF: np.ndarray
    faxis: np.ndarray  # axis of face normal (L -> R direction)
    fsign: np.ndarray  # +1 if L->R is along +axis (box); edge orientation (network)
    B: np.ndarray
    AB: np.ndarray
    dB: np.ndarray
    XB: np.ndarray
    baxis: np.ndarray
    bsign: np.ndarray  # outward normal sign along baxis
    h: float
    edge_of_cell: np.ndarray = field(default=None)
    edge_of_face: np.ndarray = field(default=None)
    edge_of_bface: np.ndarray = field(default=None)
    periodic: bool = False

    @property
    def n(self) -> int:
        return self.V.size

    def topology(self) -> dict:
        """Cell-complex invariants of the dual graph (cells = vertices, faces = edges)."""
        nv, ne = self.n, self.L.size
        # connected components via union-find
        parent = list(range(nv))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for a, b in zip(self.L, self.R):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[ra] = rb
        b0 = len({find(i) for i in range(nv)})
        return {
            "vertices": nv,
            "edges": ne,
            "b0": b0,
            "cycle_rank_b1_graph": ne - nv + b0,
            "boundary_faces": int(self.B.size),
        }


def box(dim: int, n: int, periodic: bool = False) -> Mesh:
    if dim not in (1, 2, 3) or n < 2:
        raise ValueError("box mesh needs dim in 1..3 and n >= 2")
    h = 1.0 / n
    shape = (n,) * dim
    idx = np.arange(n**dim).reshape(shape)
    centres = (np.arange(n) + 0.5) * h
    grids = np.meshgrid(*([centres] * dim), indexing="ij")
    X = np.stack([g.ravel() for g in grids], axis=1)
    V = np.full(n**dim, h**dim)
    L, R, XF, fax, fsg = [], [], [], [], []
    B, XB, bax, bsg = [], [], [], []
    for ax in range(dim):
        sl_lo = [slice(None)] * dim
        sl_hi = [slice(None)] * dim
        sl_lo[ax] = slice(0, n - 1)
        sl_hi[ax] = slice(1, n)
        lo = idx[tuple(sl_lo)].ravel()
        hi = idx[tuple(sl_hi)].ravel()
        xf = X[lo].copy()
        xf[:, ax] += 0.5 * h
        L.append(lo)
        R.append(hi)
        XF.append(xf)
        fax.append(np.full(lo.size, ax))
        fsg.append(np.ones(lo.size))
        first = [slice(None)] * dim
        first[ax] = 0
        last = [slice(None)] * dim
        last[ax] = n - 1
        c0 = idx[tuple(first)].ravel()
        c1 = idx[tuple(last)].ravel()
        if periodic:
            xf = X[c1].copy()
            xf[:, ax] = 1.0
            L.append(c1)
            R.append(c0)
            XF.append(xf)
            fax.append(np.full(c1.size, ax))
            fsg.append(np.ones(c1.size))
        else:
            x0 = X[c0].copy()
            x0[:, ax] = 0.0
            x1 = X[c1].copy()
            x1[:, ax] = 1.0
            B += [c0, c1]
            XB += [x0, x1]
            bax += [np.full(c0.size, ax), np.full(c1.size, ax)]
            bsg += [-np.ones(c0.size), np.ones(c1.size)]
    cat = lambda xs, k=None: np.concatenate(xs) if xs else np.zeros((0,) if k is None else (0, k))
    A = h ** (dim - 1)
    Lc = cat(L).astype(int)
    Bc = cat(B).astype(int) if B else np.zeros(0, int)
    return Mesh(
        geometry={1: "line_1d", 2: "plane_2d", 3: "volume_3d"}[dim],
        dim=dim,
        V=V,
        X=X,
        L=Lc,
        R=cat(R).astype(int),
        A=np.full(Lc.size, A),
        d=np.full(Lc.size, h),
        XF=np.concatenate(XF),
        faxis=cat(fax).astype(int),
        fsign=cat(fsg),
        B=Bc,
        AB=np.full(Bc.size, A),
        dB=np.full(Bc.size, 0.5 * h),
        XB=np.concatenate(XB) if XB else np.zeros((0, dim)),
        baxis=cat(bax).astype(int) if bax else np.zeros(0, int),
        bsign=cat(bsg) if bsg else np.zeros(0),
        h=h,
        periodic=periodic,
    )


NETWORK_WEIGHTS = (0.0, 0.25, 0.5)  # per-edge shape weights used by exact solutions
NETWORK_SLOPES = (-0.2, 0.1, 0.1)  # per-edge slopes; sum to zero (Kirchhoff)


def network(m: int) -> Mesh:
    """Three unit edges meeting at a junction (s = 0); leaves at s = 1.

    Node-based finite volume: nodes s_j = j h, j = 0..m-1 per edge, h = 1/(m - 1/2),
    junction shared. Leaf (s = 1) is a boundary face at distance h/2 from the last
    node, matching the cell-centred box treatment.
    Columns of X: s, w_e, edge index (only s is differentiable).
    """
    if m < 2:
        raise ValueError("network needs m >= 2 segments per edge")
    h = 1.0 / (m - 0.5)  # last node at s = 1 - h/2: leaf face at half spacing
    ne = len(NETWORK_WEIGHTS)
    X = [[0.0, 0.0, -1.0]]
    V = [ne * h / 2]
    ecell = [-1]
    L, R, XF, fsg, eface = [], [], [], [], []
    B, XB, eb = [], [], []
    for e in range(ne):
        prev = 0
        for j in range(1, m):
            X.append([j * h, NETWORK_WEIGHTS[e], e])
            V.append(h)
            ecell.append(e)
            cur = len(X) - 1
            L.append(prev)
            R.append(cur)
            XF.append([(j - 0.5) * h, NETWORK_WEIGHTS[e], e])
            fsg.append(1.0)
            eface.append(e)
            prev = cur
        B.append(prev)
        XB.append([1.0, NETWORK_WEIGHTS[e], e])
        eb.append(e)
    nf, nb = len(L), len(B)
    return Mesh(
        geometry="network",
        dim=1,
        V=np.array(V),
        X=np.array(X),
        L=np.array(L),
        R=np.array(R),
        A=np.ones(nf),
        d=np.full(nf, h),
        XF=np.array(XF),
        faxis=np.zeros(nf, int),
        fsign=np.array(fsg),
        B=np.array(B),
        AB=np.ones(nb),
        dB=np.full(nb, 0.5 * h),
        XB=np.array(XB),
        baxis=np.zeros(nb, int),
        bsign=np.ones(nb),
        h=h,
        edge_of_cell=np.array(ecell),
        edge_of_face=np.array(eface),
        edge_of_bface=np.array(eb),
    )


def build(geometry: str, n: int, periodic: bool = False) -> Mesh:
    if geometry == "network":
        if periodic:
            raise ValueError("network geometry has no periodic (torus) form")
        return network(n)
    if geometry not in GEOMETRIES:
        raise ValueError(f"unknown geometry {geometry}")
    return box(GEOMETRIES[geometry], n, periodic)


def default_levels(geometry: str) -> tuple[int, ...]:
    return {"line_1d": (16, 32, 64), "plane_2d": (8, 16, 32), "volume_3d": (6, 12, 24), "network": (16, 32, 64)}[
        geometry
    ]


def observed_order(errors, hs) -> float:
    e = np.asarray(errors, float)
    h = np.asarray(hs, float)
    if np.any(e <= 0):
        return float("inf")
    return float(np.polyfit(np.log(h), np.log(e), 1)[0])


def coords_product(*axes):
    return list(itertools.product(*axes))
