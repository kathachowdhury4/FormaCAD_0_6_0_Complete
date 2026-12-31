"""Finite probabilistic and reinforcement-learning screening tools."""

import typing as _sl_typing

import itertools
import numpy as np
from kernels.structures.schema import require, integer
from kernels.structures.engine import plain


def hidden_markov(
    initial: "_sl_typing.Any",
    transition: "_sl_typing.Any",
    emission: "_sl_typing.Any",
    observations: "_sl_typing.Any",
) -> "_sl_typing.Any":
    p = np.asarray(initial, float)
    a = np.asarray(transition, float)
    b = np.asarray(emission, float)
    n = len(p)
    require(
        2 <= n <= 20
        and a.shape == (n, n)
        and b.ndim == 2
        and b.shape[0] == n
        and all(np.isfinite(v).all() and np.all(v >= 0) for v in (p, a, b))
        and np.isclose(p.sum(), 1)
        and np.allclose(a.sum(1), 1)
        and np.allclose(b.sum(1), 1),
        "Stochastic matrices",
    )
    require(
        isinstance(observations, list)
        and 1 <= len(observations) <= 2000
        and all(type(i) is int and 0 <= i < b.shape[1] for i in observations),
        "Discrete observations",
    )
    f = p * b[:, observations[0]]
    scale = f.sum()
    require(scale > 0, "Impossible observation")
    f /= scale
    ll = np.log(scale)
    rows = [f.copy()]
    with np.errstate(divide="ignore"):
        lp = np.log(p)
        la = np.log(a)
        lb = np.log(b)
    v = lp + lb[:, observations[0]]
    back = []
    for i in observations[1:]:
        f = (f @ a) * b[:, i]
        scale = f.sum()
        require(scale > 0, "Impossible observation")
        f /= scale
        ll += np.log(scale)
        rows.append(f.copy())
        z = v[:, None] + la
        back.append(np.argmax(z, axis=0))
        v = np.max(z, axis=0) + lb[:, i]
    path = [int(np.argmax(v))]
    for j in reversed(back):
        path.append(int(j[path[-1]]))
    return plain(
        {
            "filtered_state_probability": rows,
            "viterbi_path": path[::-1],
            "log_likelihood": ll,
            "advisory_only": True,
        }
    )


def bayesian_network(
    nodes: "_sl_typing.Any", evidence: "_sl_typing.Any", query: "_sl_typing.Any"
) -> "dict[_sl_typing.Any, _sl_typing.Any]":
    require(isinstance(nodes, list) and 1 <= len(nodes) <= 15, "Binary DAG of at most 15 nodes")
    ids = []
    spec = {}
    for n in nodes:
        k = n["id"]
        parents = n["parents"]
        cpt = np.asarray(n["probability_true"], float)
        require(
            isinstance(k, str)
            and k not in spec
            and len(set(parents)) == len(parents)
            and set(parents) <= set(ids)
            and cpt.shape == (2 ** len(parents),)
            and np.all((cpt >= 0) & (cpt <= 1)),
            "Topological order and valid CPT required",
        )
        ids.append(k)
        spec[k] = (parents, cpt)
    require(
        query in ids
        and isinstance(evidence, dict)
        and set(evidence) <= set(ids)
        and all(type(v) is bool for v in evidence.values()),
        "Valid binary query/evidence",
    )
    total = positive = 0.0
    for bits in itertools.product((0, 1), repeat=len(ids)):
        a = dict(zip(ids, bits, strict=False))
        if any(a[k] != v for k, v in evidence.items()):
            continue
        p = 1.0
        for k, (parents, cpt) in spec.items():
            j = 0
            for par in parents:
                j = 2 * j + a[par]
            prob = cpt[j]
            p *= prob if a[k] else 1 - prob
        total += p
        positive += p * a[query]
    require(total > 0, "Evidence impossible")
    return {
        "probability_true": float(positive / total),
        "evidence_probability": float(total),
        "advisory_only": True,
    }


def reinforcement_q(
    transition: "_sl_typing.Any",
    rewards: "_sl_typing.Any",
    start: "int",
    episodes: "int" = 500,
    horizon: "int" = 20,
    discount: "int | float" = 0.95,
    seed: "int | float" = 42,
) -> "_sl_typing.Any":
    t = np.asarray(transition, float)
    r = np.asarray(rewards, float)
    require(
        t.ndim == 3
        and 2 <= t.shape[0] <= 50
        and t.shape[2] == t.shape[0]
        and 1 <= t.shape[1] <= 20
        and r.shape == t.shape[:2]
        and np.isfinite(t).all()
        and np.isfinite(r).all()
        and np.all(t >= 0)
        and np.allclose(t.sum(2), 1),
        "Finite MDP transitions and rewards",
    )
    n, a, _ = t.shape
    start = integer(start, "start", 0, n - 1)
    episodes = integer(episodes, "episodes", 10, 5000)
    horizon = integer(horizon, "horizon", 1, 100)
    require(0 <= discount < 1, "Discount")
    require(episodes * horizon <= 200000, "Training budget")
    rng = np.random.default_rng(seed)
    q = np.zeros((n, a))
    vis = np.zeros_like(q)
    for ep in range(episodes):
        s = start
        for _ in range(horizon):
            action = (
                int(rng.integers(a)) if rng.random() < max(0.05, 0.5 * (1 - ep / episodes)) else int(np.argmax(q[s]))
            )
            ns = rng.choice(n, p=t[s, action])
            vis[s, action] += 1
            q[s, action] += (r[s, action] + discount * np.max(q[ns]) - q[s, action]) / np.sqrt(vis[s, action])
            s = ns
    residual = np.max(abs(q - (r + discount * np.einsum("san,n->sa", t, q.max(1)))))
    return plain(
        {
            "algorithm": "tabular_q_learning",
            "q_values": q,
            "policy": q.argmax(1),
            "visits": vis,
            "bellman_residual": residual,
            "advisory_only": True,
        }
    )
