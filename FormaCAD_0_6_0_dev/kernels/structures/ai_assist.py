"""Grounded local assistance; no autonomous execution of generated commands."""

import typing as _sl_typing

from collections import Counter
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from kernels.structures.schema import require, index_hash
from kernels.structures.engine import plain
from kernels.structures.examples import TEMPLATES
from kernels.structures.advanced_frame import extended_model, solve_advanced
from kernels.structures.project_tools import audit


def engineering_retrieval(
    question: "_sl_typing.Any", documents: "_sl_typing.Any", top_k: "int | float" = 4
) -> "_sl_typing.Any":
    require(
        isinstance(question, str)
        and 1 <= len(question) <= 2000
        and isinstance(documents, list)
        and 1 <= len(documents) <= 200,
        "Bounded query and customer document chunks required",
    )
    require(
        all(
            isinstance(d, dict)
            and set(d) == {"id", "text", "source"}
            and all(isinstance(v, str) and 1 <= len(v) <= 12000 for v in d.values())
            for d in documents
        ),
        "Document ID, source and text required",
    )
    require(len({d["id"] for d in documents}) == len(documents), "Unique document IDs")
    require(type(top_k) is int and 1 <= top_k <= 20, "Retrieval budget")
    matrix = TfidfVectorizer(ngram_range=(1, 2), max_features=20000).fit_transform(
        [d["text"] for d in documents] + [question]
    )
    score = (matrix[:-1] @ matrix[-1].T).toarray().ravel()
    return plain(
        {
            "question": question,
            "evidence": [{**documents[i], "similarity": score[i]} for i in np.argsort(-score)[:top_k] if score[i] > 0],
            "scope": "Lexical retrieval of supplied sources; no standard interpretation or generated regulatory claim",
        }
    )


def model_prompt(prompt: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(isinstance(prompt, str) and 1 <= len(prompt) <= 500, "Bounded instruction")
    text = prompt.lower()
    matches = [k for k in TEMPLATES if re.search(r"\b" + re.escape(k.replace("_", " ")) + r"\b", text)]
    require(len(matches) == 1, "Use one supported template: " + ", ".join(TEMPLATES))
    # Explicit template matching, not an LLM; do not ignore unparsed dimensions.
    m = TEMPLATES[matches[0]]()
    return {
        "template": matches[0],
        "proposed_model": m,
        "input_prompt": prompt,
        "unparsed_input_requires_review": True,
        "model_applied": False,
        "scope": "Template proposal only; all example dimensions and loads must be reviewed and edited",
    }


def model_knowledge_graph(model: "_sl_typing.Any") -> "dict[_sl_typing.Any, _sl_typing.Any]":
    m = extended_model(model)
    nodes = []
    edges = []
    for k, kind in (
        ("nodes", "joint"),
        ("members", "member"),
        ("materials", "material"),
        ("sections", "section"),
        ("cases", "load_case"),
    ):
        nodes.extend({"id": kind + ":" + row["id"], "type": kind} for row in m[k])
    for b in m["members"]:
        for key, kind in (("i", "joint"), ("j", "joint"), ("material", "material"), ("section", "section")):
            edges.append({"source": "member:" + b["id"], "relation": key, "target": kind + ":" + b[key]})
    for c in m["cases"]:
        for row in c.get("nodal", []):
            edges.append({"source": "load_case:" + c["id"], "relation": "nodal_load", "target": "joint:" + row["node"]})
        for row in c.get("uniform", []):
            edges.append(
                {
                    "source": "load_case:" + c["id"],
                    "relation": "uniform_load",
                    "target": "member:" + row["member"],
                }
            )
    counts = Counter(e["target"] for e in edges if e["relation"] in ("i", "j"))
    return {
        "model_sha256": index_hash(m),
        "entities": nodes,
        "relationships": edges,
        "joint_degree": dict(counts),
    }


def engineering_assistant(
    model: "_sl_typing.Any", include_solver: "bool" = False
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(type(include_solver) is bool, "Explicit solve toggle")
    m = extended_model(model)
    find = audit(m)
    g = model_knowledge_graph(m)
    results = None
    error = None
    if include_solver:
        try:
            results = solve_advanced(m)
        except (ValueError, ArithmeticError) as e:
            error = str(e)
    return {
        "model_sha256": index_hash(m),
        "validation_agent": find,
        "connectivity_agent": g,
        "load_review_agent": {
            "cases": [c["id"] for c in m["cases"]],
            "combinations": [c["id"] for c in m["combinations"]],
            "requires_manual_load_completeness_review": True,
        },
        "solver_diagnostic_agent": {"executed": include_solver, "error": error, "result": results},
        "design_review_agent": {
            "recommendation": "Run engineering_workflow with project-specific screening limits, then applicable country clauses."
        },
        "model_applied": False,
        "scope": "Deterministic engineering assistants, not LLM agents; no autonomous design change",
    }


def local_genai(
    prompt: "_sl_typing.Any", documents: "_sl_typing.Any" = None, max_new_tokens: "int" = 128
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    import os
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
    from kernels.structures.schema import integer

    require(isinstance(prompt, str) and 1 <= len(prompt) <= 4000, "Bounded prompt")
    path = os.environ.get("STRUCTURAL_LOCAL_LLM")
    require(
        path and os.path.isdir(path),
        "Administrator must configure a trusted local model folder: STRUCTURAL_LOCAL_LLM",
    )
    max_new_tokens = integer(max_new_tokens, "token limit", 16, 512)
    evidence = engineering_retrieval(prompt, documents)["evidence"] if documents else []
    text = (
        "Provide advisory engineering suggestions only. Cite supplied evidence IDs; never claim compliance or alter the model.\nEvidence:\n"
        + str(evidence)[:8000]
        + "\nQuestion: "
        + prompt
        + "\nAnswer:"
    )
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    net = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    net.eval()
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=2048)
    with torch.no_grad():
        out = net.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    return {
        "draft": tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True),
        "evidence": evidence,
        "requires_engineer_review": True,
        "model_applied": False,
    }


def assistant_task(task: "_sl_typing.Any", payload: "_sl_typing.Any", execute: "bool" = False) -> "_sl_typing.Any":
    """Explicit bounded agent handoff to existing engineering operations.
    Draft mode is the default, with no execution or model changes."""
    from kernels.structures.industry import execute_operation, OPS

    routes = {
        "validation": "audit",
        "load_configuration": "combinations",
        "design_code": "jurisdiction_catalogue",
        "solver_diagnostic": "sparse_diagnostics",
        "design_review": "engineering_workflow",
        "optimization": "risk_section_optimizer",
        "comparison": "compare_results",
        "interoperability": "exchange_bundle",
        "test_generation": "generated_test_cases",
        "knowledge_graph": "model_knowledge_graph",
        "structural_report": "structural_report_draft",
        "document_retrieval": "engineering_retrieval",
        "drawing_interpretation": "import_dxf",
        "model_proposal": "model_prompt",
        "conversation": "local_genai",
    }
    require(
        task in routes and type(execute) is bool and isinstance(payload, dict),
        "Explicit supported assistant task and object payload",
    )
    operation = routes[task]
    require(operation in OPS, "Assistant operation unavailable")
    result = {
        "task": task,
        "operation": operation,
        "executed": False,
        "payload": payload,
        "model_applied": False,
        "scope": "Allowlisted deterministic task routing. Optional local LLM generates advisory drafts only. Test agent generates bounded linear metamorphic test specifications.",
    }
    if execute:
        result.update(result=execute_operation(operation, payload), executed=True)
    return result


def generated_test_cases(
    model: "_sl_typing.Any",
    cases: "_sl_typing.Any",
    node: "_sl_typing.Any",
    dof: "int | float" = 2,
    scales: "_sl_typing.Any" = None,
    execute: "bool" = False,
) -> "_sl_typing.Any":
    """Generate model-specific metamorphic tests for linear load superposition."""
    from kernels.structures.schema import num

    require(type(execute) is bool, "Explicit execution")
    m = extended_model(model)
    require(isinstance(cases, list) and 1 <= len(cases) <= 6, "Case selection required")
    scales = [0.5, 1.0, 1.5, 2.0] if scales is None else scales
    require(isinstance(scales, list) and 1 <= len(scales) <= 20, "Test scale count")
    scales = [num(v, "scale", 0.01, 10.0) for v in scales]
    specs = [
        {
            "id": "SCALE-" + str(i + 1),
            "cases": cases,
            "scale": s,
            "node": node,
            "dof": dof,
            "expected_relation": "u_scaled = scale * u_original",
        }
        for i, s in enumerate(scales)
    ]
    result = {
        "model_sha256": index_hash(m),
        "generated_cases": specs,
        "executed": False,
        "scope": "Generated metamorphic test specifications; no independent physical experiments",
    }
    if execute:
        # Actual response probe at each scale using conventional dense system.
        from kernels.structures.advanced_frame import editor_model, has_extensions
        from kernels.structures.engine import System
        from kernels.structures.second_order import get_case
        from scipy.linalg import solve

        z = editor_model(model)
        require(not has_extensions(z), "Unextended linear model only")
        sy = System(z)
        require(node in sy.ids and type(dof) is int and 0 <= dof < 6, "Node and DOF")
        j = 6 * sy.ids.index(node) + dof
        require(j in sy.free, "Free DOF required")
        i = list(sy.free).index(j)
        f = sum(get_case(sy, c)[0][sy.free] for c in cases)

        def response(s: "_sl_typing.Any") -> "_sl_typing.Any":
            return sy.D[i] * solve(sy.Ks, sy.D * (s * f), assume_a="pos")[i]

        base = response(1)
        for row, s in zip(specs, scales, strict=False):
            actual = response(s)
            expected = s * base
            err = abs(actual - expected) / max(1e-20, abs(expected), abs(actual))
            row.update(
                actual=float(actual),
                expected=float(expected),
                relative_error=float(err),
                passed=bool(err < 1e-8),
            )
        result["executed"] = True
    return result


def structural_report_draft(
    model: "_sl_typing.Any", cases: "_sl_typing.Any" = None
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    r = solve_advanced(model)
    selected = list(r["results"]) if cases is None else cases
    require(
        isinstance(selected, list) and 1 <= len(selected) <= 100 and set(selected) <= set(r["results"]),
        "Valid explicit cases",
    )
    lines = [
        "Structural analysis draft — not certification",
        f"Model SHA-256: {r['model_sha256']}",
        f"Nodes: {r['nodes']}; members: {r['members']}",
        r["scope"],
    ]
    for c in selected:
        x = r["results"][c]
        lines.append(
            f"Case {c}: peak nodal translation {x['max_nodal_translation_m']:.6g} m; global force residual {x['relative_force_error']:.3g}; global moment residual {x['relative_moment_error']:.3g}."
        )
    lines.append("No design-code compliance or safety approval inferred; independent engineer review required.")
    return {"report_text": "\n".join(lines), "model_sha256": r["model_sha256"], "advisory_only": True}
