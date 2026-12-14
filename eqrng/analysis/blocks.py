"""Test częstości w blokach 12 000 bitów (porównanie z H3: 2/100 vs 100/100)."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erfc

ALPHA = 0.01
BLOCK_BITS = 12_000


def block_frequency_pvalues(bits: np.ndarray, block: int = BLOCK_BITS) -> np.ndarray:
    nb = len(bits) // block
    if nb == 0:
        return np.zeros(0)
    b = np.asarray(bits[: nb * block], dtype=np.int64).reshape(nb, block)
    s = 2 * b.sum(axis=1) - block
    return erfc(np.abs(s) / math.sqrt(block) / math.sqrt(2.0))


def block_report(streams: dict[str, np.ndarray], block: int = BLOCK_BITS, min_blocks: int = 100) -> dict:
    out: dict = {"block_bits": block, "alpha": ALPHA, "min_blocks": min_blocks,
                 "window": "kolejne, nienakładające się bloki od początku strumienia", "streams": {}}
    pvals = {}
    for name, s in streams.items():
        p = block_frequency_pvalues(s, block)
        pvals[name] = p
        nb = len(p)
        rej = int(np.sum(p < ALPHA))
        out["streams"][name] = {
            "n_blocks": nb, "rejected": rej, "rejected_fraction": rej / nb if nb else float("nan"),
            "expected_rejected": ALPHA * nb, "in_range": nb >= min_blocks,
            "note": "" if nb >= min_blocks else f"{nb} < {min_blocks} bloków – poza zakresem porównania z H3",
            "ones_fraction": float(np.mean(s)) if len(s) else float("nan"),
        }
    if "S_pub" in pvals:
        pub = pvals["S_pub"]
        joint = {}
        for name, p in pvals.items():
            if not name.startswith("S_priv"):
                continue
            m = min(len(pub), len(p))
            passed_pub = pub[:m] >= ALPHA
            joint[name] = {"blocks": m, "public_passed": int(passed_pub.sum()),
                           "private_rejected_given_public_passed": int(np.sum(passed_pub & (p[:m] < ALPHA)))}
        out["private_rejected_when_public_passed"] = joint
    return out
