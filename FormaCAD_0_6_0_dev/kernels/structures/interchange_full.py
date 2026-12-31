"""Lossless application-specific tabular format with explicit record types.
A documented original schema, not an IFC or commercial proprietary format."""

import typing as _sl_typing

import csv
import io
import json
from kernels.structures.schema import require, index_hash, ident
from kernels.structures.advanced_frame import extended_model


def export_project_csv(model: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    s = io.StringIO(newline="")
    w = csv.writer(s)
    w.writerow(["schema", "record_type", "record_id", "payload_json"])
    w.writerow(
        [
            "forma-1",
            "project",
            "project",
            json.dumps({"name": m["name"], "units": m["units"]}, ensure_ascii=False, separators=(",", ":")),
        ]
    )
    for key in ("nodes", "materials", "sections", "members", "cases", "combinations"):
        for r in m[key]:
            w.writerow(
                [
                    "forma-1",
                    key,
                    r["id"],
                    json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                ]
            )
    return {
        "csv": s.getvalue(),
        "model_sha256": index_hash(m),
        "scope": "Forma CSV record schema; nested load structures are JSON in quoted cells",
    }


def import_project_csv(csv_text: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(isinstance(csv_text, str) and len(csv_text) <= 2_000_000, "CSV size bound")
    r = csv.DictReader(io.StringIO(csv_text))
    require(r.fieldnames == ["schema", "record_type", "record_id", "payload_json"], "Unknown record schema")
    m = {k: [] for k in ("nodes", "materials", "sections", "members", "cases", "combinations")}
    header = False
    count = 0

    def pairs(z: "_sl_typing.Any") -> "_sl_typing.Any":
        out = {}
        for k, v in z:
            require(k not in out, "Duplicate JSON key")
            out[k] = v
        return out

    def bad(x: "_sl_typing.Any") -> "None":
        raise ValueError("Nonfinite JSON")

    for v in r:
        count += 1
        require(count <= 15000 and None not in v and None not in v.values(), "CSV bound or malformed record")
        require(v["schema"] == "forma-1", "Unknown schema")
        q = json.loads(v["payload_json"], object_pairs_hook=pairs, parse_constant=bad)
        k = v["record_type"]
        require(isinstance(q, dict), "Record not object")
        if k == "project":
            require(
                not header and set(q) == {"name", "units"} and v["record_id"] == "project",
                "Bad project header",
            )
            m.update(q)
            header = True
        else:
            require(
                k in m and isinstance(m[k], list) and q.get("id") == v["record_id"],
                "Unknown record type or mismatch",
            )
            m[k].append(q)
    require(header, "Missing header")
    m = extended_model(m)
    return {
        "model": m,
        "model_sha256": index_hash(m),
        "semantic_loss": [],
        "scope": "Original application format only. Unsupported records rejected, not discarded.",
    }


def map_external_ids(
    model: "_sl_typing.Any",
    material_map: "_sl_typing.Any",
    section_map: "_sl_typing.Any",
    source: "_sl_typing.Any",
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    require(isinstance(source, str) and source.strip(), "Source metadata required")
    M = {r["id"]: r for r in m["materials"]}
    S = {r["id"]: r for r in m["sections"]}
    out = {}
    for label, mp, table in (("material", material_map, M), ("section", section_map, S)):
        require(isinstance(mp, dict) and len(mp) <= 10000, "Mapping object bound")
        rows = []
        for k, v in mp.items():
            ident(k, "external identifier")
            require(v in table, "External mapping points to unknown local definition")
            rows.append({"external": k, "local": v, "local_definition_sha256": index_hash(table[v])})
        out[label] = rows
    return {
        "source": source,
        "model_sha256": index_hash(m),
        "mapping": out,
        "scope": "Version-by-digest identifier mapping only; external equivalence must be reviewed",
    }
