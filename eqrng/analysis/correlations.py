"""Korelacje (6.6): Pearson przed/po selekcji, autokorelacja, korelacja wzajemna, informacja wzajemna."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaincc


def pair_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    if n == 0:
        return {"n": 0}
    ham = float(np.count_nonzero(a != b)) / n
    af, bf = a.astype(np.float64), b.astype(np.float64)
    sa, sb = af.std(), bf.std()
    r = float(np.mean((af - af.mean()) * (bf - bf.mean())) / (sa * sb)) if sa > 0 and sb > 0 else float("nan")
    joint = np.bincount(a.astype(np.intp) * 2 + b.astype(np.intp), minlength=4).astype(np.float64) / n
    px = np.array([joint[0] + joint[1], joint[2] + joint[3]])
    py = np.array([joint[0] + joint[2], joint[1] + joint[3]])
    mi = 0.0
    for i in range(2):
        for j in range(2):
            pij = joint[i * 2 + j]
            if pij > 0:
                mi += pij * math.log2(pij / (px[i] * py[j]))
    mi = max(mi, 0.0)
    g = 2.0 * n * math.log(2) * mi            # statystyka G ~ chi2(1) przy niezależności
    return {"n": n, "hamming_norm": ham, "pearson_r": r, "r_band_95": 1.96 / math.sqrt(n),
            "mutual_info_bits": mi, "G_stat": g, "independence_p_value": float(gammaincc(0.5, g / 2.0))}


def pearson_matrix(streams: dict[str, np.ndarray]) -> dict:
    names = list(streams)
    out = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out[f"{a}~{b}"] = pair_metrics(streams[a], streams[b])
    return out


def acf(x: np.ndarray, maxlag: int) -> np.ndarray:
    x = x - x.mean()
    d = float(np.dot(x, x))
    if d == 0:
        return np.full(maxlag, np.nan)
    return np.array([float(np.dot(x[:-k], x[k:])) / d for k in range(1, maxlag + 1)])


def ccf(x1: np.ndarray, x2: np.ndarray, maxlag: int) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(x1), len(x2))
    x1, x2 = x1[:n] - x1[:n].mean(), x2[:n] - x2[:n].mean()
    d = math.sqrt(float(np.dot(x1, x1)) * float(np.dot(x2, x2)))
    lags = np.arange(-maxlag, maxlag + 1)
    vals = []
    for L in lags:
        if L >= 0:
            vals.append(float(np.dot(x1[: n - L], x2[L:])) / d if d else np.nan)
        else:
            vals.append(float(np.dot(x1[-L:], x2[: n + L])) / d if d else np.nan)
    return lags, np.array(vals)


def serial_correlations(streams: dict[str, np.ndarray], maxlag: int = 50) -> dict:
    out: dict = {"acf": {}, "maxlag": maxlag}
    for name, s in streams.items():
        if len(s) <= maxlag + 1:
            continue
        x = 2.0 * s - 1.0
        a = acf(x, maxlag)
        band = 1.96 / math.sqrt(len(s))
        out["acf"][name] = {"values": a.tolist(), "band_95": band, "n": len(s),
                            "outside_band": int(np.sum(np.abs(a) > band)),
                            "expected_outside_band": 0.05 * maxlag}
    if "S_pub" in streams and "S_priv_1" in streams and min(len(streams["S_pub"]), len(streams["S_priv_1"])) > maxlag:
        x1, x2 = 2.0 * streams["S_pub"] - 1.0, 2.0 * streams["S_priv_1"] - 1.0
        lags, c = ccf(x1, x2, maxlag)
        band = 1.96 / math.sqrt(min(len(x1), len(x2)))
        out["ccf_S_pub_S_priv_1"] = {"lags": lags.tolist(), "values": c.tolist(), "band_95": band,
                                     "outside_band": int(np.sum(np.abs(c) > band)),
                                     "expected_outside_band": 0.05 * len(lags)}
    return out
