"""Macierz błędów odczytu P(zmierzone | przygotowane) ze stanów bazowych B_k."""

from __future__ import annotations

import numpy as np

from ..layouts import Configuration, qb_name
from .stats import wilson


def confusion(counts: np.ndarray) -> np.ndarray:
    """counts[k, m] -> P(m | k) (wiersze = stan przygotowany)."""
    tot = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, tot, out=np.zeros_like(counts, dtype=np.float64), where=tot > 0)


def marginal_errors(counts: np.ndarray, n: int) -> list[dict]:
    """Brzegowe P(0|1), P(1|0) dla każdego bitu i (bit i <-> active[i])."""
    K = 2 ** n
    ks = np.arange(K)
    out = []
    for i in range(n):
        prep1 = ((ks >> i) & 1) == 1
        meas1 = ((ks >> i) & 1) == 1
        k01 = int(counts[np.ix_(prep1, ~meas1)].sum())
        n1 = int(counts[prep1].sum())
        k10 = int(counts[np.ix_(~prep1, meas1)].sum())
        n0 = int(counts[~prep1].sum())
        out.append({"P(0|1)": wilson(k01, n1), "P(1|0)": wilson(k10, n0)})
    return out


def readout_report(cfg: Configuration, counts: np.ndarray) -> dict:
    n = cfg.n
    conf = confusion(counts)
    marg = marginal_errors(counts, n)
    return {
        "config": cfg.id,
        "active": [qb_name(q) for q in cfg.active],
        "basis_label_order": "bit i indeksu <-> active[i]",
        "shots_per_prepared_state": counts.sum(axis=1).tolist(),
        "confusion": conf.tolist(),
        "assignment_fidelity_mean": float(np.mean(np.diag(conf))),
        "marginals": {qb_name(q): marg[i] for i, q in enumerate(cfg.active)},
    }


def pooled_marginals(per_config: dict[str, dict]) -> dict:
    """P(0|1), P(1|0) na kubit fizyczny łącznie ze wszystkich konfiguracji."""
    acc: dict[str, dict[str, list[int]]] = {}
    for rep in per_config.values():
        for q, m in rep["marginals"].items():
            a = acc.setdefault(q, {"k01": 0, "n1": 0, "k10": 0, "n0": 0})
            a["k01"] += m["P(0|1)"]["k"]
            a["n1"] += m["P(0|1)"]["n"]
            a["k10"] += m["P(1|0)"]["k"]
            a["n0"] += m["P(1|0)"]["n"]
    return {q: {"P(0|1)": wilson(a["k01"], a["n1"]), "P(1|0)": wilson(a["k10"], a["n0"])}
            for q, a in sorted(acc.items())}
