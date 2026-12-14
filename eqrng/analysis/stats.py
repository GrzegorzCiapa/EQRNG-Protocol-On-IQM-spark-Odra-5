"""Pomocnicze statystyki: proporcje z przedziałami 95%, porównania."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> dict:
    """Proporcja k/n z 95% przedziałem Wilsona i błędem standardowym."""
    if n <= 0:
        return {"k": int(k), "n": int(n), "p": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "se": float("nan")}
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"k": int(k), "n": int(n), "p": p, "lo": c - h, "hi": c + h, "se": math.sqrt(max(p * (1 - p), 1e-300) / n)}


def ones(bits: np.ndarray) -> dict:
    return wilson(int(np.count_nonzero(bits)), int(bits.size))


def diff_test(p1: float, se1: float, p2: float, se2: float) -> dict:
    """Różnica dwóch niezależnych oszacowań, test z (dwustronny)."""
    d = p1 - p2
    se = math.sqrt(se1 ** 2 + se2 ** 2)
    if not se or math.isnan(se):
        return {"diff": d, "se": se, "z": float("nan"), "p_value": float("nan"), "lo": float("nan"),
                "hi": float("nan")}
    z = d / se
    return {"diff": d, "se": se, "z": z, "p_value": float(2 * norm.sf(abs(z))), "lo": d - Z95 * se,
            "hi": d + Z95 * se}


def consistent(p1, se1, p2, se2, alpha: float = 0.01) -> bool:
    return diff_test(p1, se1, p2, se2)["p_value"] >= alpha
