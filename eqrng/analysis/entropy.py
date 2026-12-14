"""Estymacja min-entropii – Most Common Value (NIST SP 800-90B §6.3.1).

To NIE jest pełna walidacja według SP 800-90B (brak testu IID, pozostałych estymatorów
nie-IID i testów restartu); haszowanie SHA-256 nie dowodzi pełnej entropii wyniku.
"""

from __future__ import annotations

import math

import numpy as np

NOTE = ("Estymator MCV (SP 800-90B §6.3.1) na bitach strumienia; to nie jest pełna walidacja SP 800-90B. "
        "Warunek wsadu do SHA-256: H_in >= 256 + 64 = 320 bitów na blok 512 bitów. "
        "Haszowanie nie dowodzi pełnej entropii wyniku.")


def mcv(bits: np.ndarray) -> dict:
    L = len(bits)
    if L < 2:
        return {"L": L, "note": "za mało danych"}
    k1 = int(np.count_nonzero(bits))
    p_hat = max(k1, L - k1) / L
    p_u = min(1.0, p_hat + 2.576 * math.sqrt(p_hat * (1 - p_hat) / (L - 1)))
    h = -math.log2(p_u)
    return {"L": L, "p_hat": p_hat, "p_upper_99": p_u, "H_min_per_bit_lower": h,
            "H_min_per_512_block": 512 * h, "meets_320_per_512": bool(512 * h >= 320.0)}


def entropy_report(streams: dict[str, np.ndarray]) -> dict:
    return {"note": NOTE, "streams": {name: mcv(s) for name, s in streams.items()}}
