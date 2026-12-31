"""Chunked parallel element assembly, optional disk-buffered sparse triplets."""

import typing as _sl_typing

from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from scipy import sparse
from kernels.structures.advanced_frame import extended_model, make_element, solve_advanced
from kernels.structures.reference_frame3d import Frame3D
from kernels.structures.sparse_core import SparseSystem
from kernels.structures.schema import require, integer
from kernels.structures.engine import plain


def parallel_sparse_frame(
    model: "_sl_typing.Any",
    case: "_sl_typing.Any",
    workers: "int" = 4,
    chunk_size: "int" = 128,
    disk_buffer: "bool" = False,
    compare_serial: "bool" = True,
) -> "_sl_typing.Any":
    m = extended_model(model)
    N = 6 * len(m["nodes"])
    nd = {r["id"]: i for i, r in enumerate(m["nodes"])}
    X = np.array([r["xyz"] for r in m["nodes"]])
    mats = {a["id"]: a for a in m["materials"]}
    secs = {a["id"]: a for a in m["sections"]}
    workers = integer(workers, "workers", 1, 16)
    chunk_size = integer(chunk_size, "chunk size", 1, 1000)
    require(type(disk_buffer) is bool and type(compare_serial) is bool, "Boolean options")
    c = next((r for r in m["cases"] if r["id"] == case), None)
    require(c is not None, "Unknown nodal case")
    require(
        not any(c["gravity"]) and not any(c[k] for k in ("uniform", "line", "point", "thermal", "settlement")),
        "Nodal load only",
    )
    members = m["members"]
    chunks = [members[i : i + chunk_size] for i in range(0, len(members), chunk_size)]

    def assemble(b: "_sl_typing.Any") -> "tuple[_sl_typing.Any, ...]":
        # Independent local kernel per chunk; no mutable shared FE kernel.
        k = Frame3D()
        for a in X:
            k.node(*a)
        rows = np.empty((len(b), 144), np.int32)
        cols = np.empty_like(rows)
        vals = np.empty((len(b), 144))
        for i, r in enumerate(b):
            e = make_element(r, nd, X, mats, secs, k)
            rows[i] = np.repeat(e.dof, 12)
            cols[i] = np.tile(e.dof, 12)
            vals[i] = (e.T.T @ e.condensed @ e.T).ravel()
        return rows.ravel(), cols.ravel(), vals.ravel()

    total = len(members) * 144
    with TemporaryDirectory(prefix="forma-triplets-") as tmp:

        def buf(name: "_sl_typing.Any", dtype: "_sl_typing.Any") -> "_sl_typing.Any":
            return (
                np.memmap(Path(tmp) / name, dtype=dtype, mode="w+", shape=(total,))
                if disk_buffer
                else np.empty(total, dtype)
            )

        r = buf("row.bin", np.int32)
        cidx = buf("col.bin", np.int32)
        v = buf("value.bin", np.float64)
        offset = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # Bound queued result buffers to one batch per worker.
            for begin in range(0, len(chunks), workers):
                for a, b, d in pool.map(assemble, chunks[begin : begin + workers]):
                    end = offset + len(a)
                    r[offset:end] = a
                    cidx[offset:end] = b
                    v[offset:end] = d
                    offset = end
        require(offset == total, "Incomplete assembly")
        if disk_buffer:
            for a in (r, cidx, v):
                a.flush()
        K = sparse.coo_matrix((v, (r, cidx)), shape=(N, N)).tocsc()
        K.sum_duplicates()
        K.eliminate_zeros()
        # Drop mappings before automatic cleanup (including Windows).
        if disk_buffer:
            for a in (r, cidx, v):
                a._mmap.close()
        del r, cidx, v
    K += sparse.diags(np.array([r["spring"] for r in m["nodes"]]).ravel())
    fixed = [6 * i + j for i, n in enumerate(m["nodes"]) for j, x in enumerate(n["fix"]) if x]
    F = np.zeros(N)
    for r in c["nodal"]:
        F[6 * nd[r["node"]] : 6 * nd[r["node"]] + 6] += r["f"]
    sys = SparseSystem(K, fixed, allow_inactive=[i for i in range(N) if i % 6 >= 3])
    u, re, info = sys.solve(F)
    diff = None
    if compare_serial:
        ref = np.array([r["displacement"] for r in solve_advanced(m)["results"][case]["nodal"]]).ravel()
        diff = np.linalg.norm(u - ref) / max(1e-20, np.linalg.norm(ref))
        require(diff < 1e-7, "Parallel versus serial discrepancy")
    return plain(
        {
            "node_ids": list(nd),
            "displacements": u.reshape(-1, 6),
            "residual": re.reshape(-1, 6),
            "workers": workers,
            "chunks": len(chunks),
            "triplets": total,
            "disk_buffer_bytes": total * 16 if disk_buffer else 0,
            "serial_relative_difference": diff,
            "solver": info,
            "scope": "Parallel local stiffness construction and deterministic ordered COO reduction; optional temporary disk-backed triplet arrays. Final sparse matrix and LU remain in memory. Nodal-only elastic frame/truss case, no distributed or GPU solver.",
        }
    )
