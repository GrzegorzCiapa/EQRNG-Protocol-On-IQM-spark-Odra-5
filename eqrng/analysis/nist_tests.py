"""Wybrane testy oparte na NIST SP 800-22 (rev. 1a).

Przeniesione z archiwum (EQRNG_Q*_Etap2_GC.ipynb) po sprawdzeniu, z poprawkami:
(a) Random Excursions Variant: cykle liczone zgodnie z normą; dopisane na końcu zero
    zamyka tylko niedokończony ostatni cykl i nie jest liczone jako powrót, gdy S_n = 0;
    raportowane J i wszystkie 18 wartości p; test „poza zakresem” przy J < 500;
(b) Non-overlapping Template: jeden szablon 000000001 – zapisane wprost w nazwie i opisie;
(c) każdy test poza zakresem stosowalności (za krótki ciąg, za mało bloków, warunek
    wstępny) ma status „POZA ZAKRESEM” i nie jest liczony do zaliczonych ani niezaliczonych.
Dodatkowo względem archiwum: Random Excursions, Maurer's Universal; Block Frequency z M
dobranym tak, by N < 100 (zalecenie NIST). Pominięty: Linear Complexity (patrz SKIPPED).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erfc, gammaincc
from scipy.stats import norm

ALPHA = 0.01
PASS, FAIL, OUT = "PASS", "FAIL", "POZA ZAKRESEM"

SKIPPED = {
    "Linear Complexity": "nie zaimplementowany (brak w archiwum; wymaga Berlekampa-Masseya dla N >= 200 bloków "
                         "po 500 bitów – pominięty, aby nie wprowadzać niesprawdzonej implementacji)",
}


def _clip(p: float) -> float:
    return float(min(1.0, max(0.0, p)))


def _res(test: str, ps: dict, note: str = "", extra: dict | None = None, applicable: bool = True) -> dict:
    return {"test": test, "applicable": applicable, "ps": {k: _clip(v) for k, v in ps.items()},
            "note": note, "extra": extra or {}}


def _out(test: str, note: str) -> dict:
    return {"test": test, "applicable": False, "ps": {}, "note": note, "extra": {}}


def status(entry: dict, p: float | None = None) -> str:
    if not entry["applicable"]:
        return OUT
    return PASS if p is not None and p >= ALPHA else FAIL


# 1 --------------------------------------------------------------------------------
def t_frequency(b):
    T = "Frequency (Monobit)"
    n = len(b)
    if n < 100:
        return _out(T, f"n={n} < 100")
    s = 2 * int(np.count_nonzero(b)) - n
    return _res(T, {"Frequency": erfc(abs(s) / math.sqrt(n) / math.sqrt(2.0))}, f"n={n}")


# 2 --------------------------------------------------------------------------------
def t_block_frequency(b, M: int | None = None):
    T = "Block Frequency"
    n = len(b)
    if n < 100:
        return _out(T, f"n={n} < 100")
    if M is None:
        M = max(20, n // 99 + 1)          # NIST: M >= 20, M > 0,01 n, N < 100
    N = n // M
    if N < 1:
        return _out(T, "N < 1")
    blocks = b[: N * M].reshape(N, M)
    pi = blocks.sum(axis=1, dtype=np.int64) / M
    chi2 = 4.0 * M * float(np.sum((pi - 0.5) ** 2))
    return _res(T, {"BlockFrequency": gammaincc(N / 2.0, chi2 / 2.0)}, f"M={M}, N={N}")


# 3 --------------------------------------------------------------------------------
def t_runs(b):
    T = "Runs"
    n = len(b)
    if n < 100:
        return _out(T, f"n={n} < 100")
    pi = np.count_nonzero(b) / n
    if abs(pi - 0.5) >= 2.0 / math.sqrt(n):
        # NIST: test Runs nie jest wykonywany, gdy test częstości nie przeszedł warunku wstępnego.
        return _res(T, {"Runs": 0.0}, f"warunek wstępny |pi-1/2| >= 2/sqrt(n) niespełniony (pi={pi:.5f}) -> p=0")
    v = 1 + int(np.count_nonzero(b[1:] != b[:-1]))
    p = erfc(abs(v - 2.0 * n * pi * (1 - pi)) / (2.0 * math.sqrt(2.0 * n) * pi * (1 - pi)))
    return _res(T, {"Runs": p}, f"n={n}")


# 4 --------------------------------------------------------------------------------
def t_longest_run(b):
    T = "Longest Run of Ones"
    n = len(b)
    if n < 128:
        return _out(T, f"n={n} < 128")
    if n >= 750_000:
        M, lo, hi = 10_000, 10, 16
        pi = np.array([0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727])
    elif n >= 6272:
        M, lo, hi = 128, 4, 9
        pi = np.array([0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124])
    else:
        M, lo, hi = 8, 1, 4
        pi = np.array([0.2148, 0.3672, 0.2305, 0.1875])
    N = n // M
    blocks = b[: N * M].reshape(N, M)
    run = np.zeros(N, dtype=np.int64)
    best = np.zeros(N, dtype=np.int64)
    for j in range(M):
        run = (run + 1) * blocks[:, j]
        np.maximum(best, run, out=best)
    idx = np.clip(best, lo, hi) - lo
    v = np.bincount(idx, minlength=len(pi)).astype(np.float64)
    chi2 = float(np.sum((v - N * pi) ** 2 / (N * pi)))
    K = len(pi) - 1
    return _res(T, {"LongestRun": gammaincc(K / 2.0, chi2 / 2.0)}, f"M={M}, N={N}, K={K}")


# 5 --------------------------------------------------------------------------------
def t_rank(b):
    T = "Binary Matrix Rank"
    n = len(b)
    N = n // 1024
    if N < 38:
        return _out(T, f"N={N} macierzy 32x32 < 38")
    arr = b[: N * 1024].reshape(N, 32, 32)
    rows = np.zeros((N, 32), dtype=np.int64)
    for k in range(32):
        rows = (rows << 1) | arr[:, :, k]
    used = np.zeros((N, 32), dtype=bool)
    rank = np.zeros(N, dtype=np.int64)
    ar = np.arange(N)
    for c in range(32):
        bit = ((rows >> c) & 1).astype(bool)
        cand = bit & ~used
        has = cand.any(axis=1)
        idx = cand.argmax(axis=1)
        pivot = rows[ar, idx]
        elim = bit & has[:, None]
        elim[ar[has], idx[has]] = False
        rows = np.where(elim, rows ^ pivot[:, None], rows)
        used[ar[has], idx[has]] = True
        rank += has
    f32 = int(np.count_nonzero(rank == 32))
    f31 = int(np.count_nonzero(rank == 31))
    f30 = N - f32 - f31
    pi = np.array([0.2887880951, 0.5775761902, 0.1336357147])
    f = np.array([f32, f31, f30], dtype=np.float64)
    chi2 = float(np.sum((f - N * pi) ** 2 / (N * pi)))
    return _res(T, {"Rank": math.exp(-chi2 / 2.0)}, f"N={N}", {"F32": f32, "F31": f31, "Frest": f30})


# 6 --------------------------------------------------------------------------------
def t_dft(b):
    T = "DFT (Spectral)"
    n = len(b) // 2 * 2
    if n < 1000:
        return _out(T, f"n={n} < 1000")
    x = 2.0 * b[:n] - 1.0
    mod = np.abs(np.fft.rfft(x))[: n // 2]
    thr = math.sqrt(math.log(1.0 / 0.05) * n)
    N0 = 0.95 * n / 2.0
    N1 = int(np.count_nonzero(mod < thr))
    d = (N1 - N0) / math.sqrt(n * 0.95 * 0.05 / 4.0)
    return _res(T, {"DFT": erfc(abs(d) / math.sqrt(2.0))}, f"N1={N1}, N0={N0:.1f}")


# 7 --------------------------------------------------------------------------------
TEMPLATE = (0, 0, 0, 0, 0, 0, 0, 0, 1)


def t_nonoverlapping(b, template=TEMPLATE, N=8):
    T = "Non-overlapping Template (jeden szablon 000000001)"
    n = len(b)
    m = len(template)
    M = n // N
    if n < 1000 or M < 2 * m:
        return _out(T, f"n={n} za małe")
    tcode = 0
    for t in template:
        tcode = (tcode << 1) | t
    W = np.zeros(N, dtype=np.float64)
    for i in range(N):
        blk = b[i * M:(i + 1) * M].astype(np.int64)
        L = M - m + 1
        code = np.zeros(L, dtype=np.int64)
        for k in range(m):
            code = (code << 1) | blk[k:k + L]
        cnt, last = 0, -m
        for p in np.flatnonzero(code == tcode):
            if p >= last + m:
                cnt += 1
                last = int(p)
        W[i] = cnt
    mu = (M - m + 1) / 2.0 ** m
    sigma2 = M * (1.0 / 2.0 ** m - (2 * m - 1) / 2.0 ** (2 * m))
    chi2 = float(np.sum((W - mu) ** 2 / sigma2))
    return _res(T, {"NonOverlapping[000000001]": gammaincc(N / 2.0, chi2 / 2.0)},
                f"jeden szablon B=000000001 (NIST przewiduje 148 szablonów dla m=9), m={m}, N={N}, M={M}")


# 8 --------------------------------------------------------------------------------
def t_overlapping(b, m=9, M=1032):
    T = "Overlapping Template"
    n = len(b)
    N = n // M
    pi = np.array([0.364091, 0.185659, 0.139381, 0.100571, 0.0704323, 0.139865])
    if N * pi.min() < 5:
        return _out(T, f"N={N}: N*pi_min < 5")
    blocks = b[: N * M].reshape(N, M).astype(np.int64)
    c = np.zeros((N, M + 1), dtype=np.int64)
    np.cumsum(blocks, axis=1, out=c[:, 1:])
    w = c[:, m:] - c[:, :-m]
    occ = np.minimum((w == m).sum(axis=1), 5)
    v = np.bincount(occ, minlength=6).astype(np.float64)
    chi2 = float(np.sum((v - N * pi) ** 2 / (N * pi)))
    return _res(T, {"Overlapping": gammaincc(5 / 2.0, chi2 / 2.0)}, f"m={m}, M={M}, N={N}")


# 9 --------------------------------------------------------------------------------
def t_universal(b):
    T = "Maurer's Universal"
    n = len(b)
    table = [(10, 10_342_400, 9.1723243, 3.356), (9, 4_654_080, 8.1764248, 3.311),
             (8, 2_068_480, 7.1836656, 3.238), (7, 904_960, 6.1962507, 3.125),
             (6, 387_840, 5.2177052, 2.954)]
    for L, nmin, ev, var in table:
        if n >= nmin:
            break
    else:
        return _out(T, f"n={n} < 387840")
    Q = 10 * 2 ** L
    nb = n // L
    K = nb - Q
    blocks = b[: nb * L].reshape(nb, L).astype(np.int64)
    codes = np.zeros(nb, dtype=np.int64)
    for k in range(L):
        codes = (codes << 1) | blocks[:, k]
    order = np.argsort(codes, kind="stable")
    sc = codes[order]
    prev = np.zeros(nb, dtype=np.int64)            # numer (od 1) poprzedniego wystąpienia, 0 = brak
    same = np.concatenate(([False], sc[1:] == sc[:-1]))
    prev[order[same]] = order[np.flatnonzero(same) - 1] + 1
    idx = np.arange(Q, nb)
    dist = (idx + 1) - prev[idx]
    fn = float(np.sum(np.log2(dist)) / K)
    c = 0.7 - 0.8 / L + (4 + 32 / L) * K ** (-3 / L) / 15
    sigma = c * math.sqrt(var / K)
    return _res(T, {"Universal": erfc(abs(fn - ev) / (math.sqrt(2) * sigma))}, f"L={L}, Q={Q}, K={K}, fn={fn:.6f}")


# 10 / 11 ----------------------------------------------------------------------------
def _cyc_counts(bits, m):
    n = len(bits)
    ext = np.concatenate((bits, bits[: m - 1])).astype(np.int64)
    codes = np.zeros(n, dtype=np.int64)
    for k in range(m):
        codes = (codes << 1) | ext[k:k + n]
    return np.bincount(codes, minlength=2 ** m)


def _psi2(bits, m):
    if m <= 0:
        return 0.0
    n = len(bits)
    c = _cyc_counts(bits, m).astype(np.float64)
    return (2.0 ** m / n) * float(np.sum(c ** 2)) - n


def t_serial(b, m: int | None = None):
    T = "Serial"
    n = len(b)
    if m is None:
        m = min(8, int(math.floor(math.log2(n))) - 3) if n > 16 else 0
    if m < 2:
        return _out(T, f"n={n} za małe")
    p1, p2, p3 = _psi2(b, m), _psi2(b, m - 1), _psi2(b, m - 2)
    d1, d2 = p1 - p2, p1 - 2 * p2 + p3
    return _res(T, {"Serial-p1": gammaincc(2.0 ** (m - 2), d1 / 2.0),
                    "Serial-p2": gammaincc(2.0 ** (m - 3), d2 / 2.0)}, f"m={m}")


def _phi(bits, m):
    n = len(bits)
    c = _cyc_counts(bits, m).astype(np.float64) / n
    c = c[c > 0]
    return float(np.sum(c * np.log(c)))


def t_apen(b, m: int | None = None):
    T = "Approximate Entropy"
    n = len(b)
    if m is None:
        m = min(8, int(math.floor(math.log2(n))) - 6) if n > 128 else 0
    if m < 1:
        return _out(T, f"n={n} za małe")
    ap = _phi(b, m) - _phi(b, m + 1)
    chi2 = 2.0 * n * (math.log(2.0) - ap)
    return _res(T, {"ApEn": gammaincc(2.0 ** (m - 1), chi2 / 2.0)}, f"m={m}")


# 12 --------------------------------------------------------------------------------
def _cusum_p(z, n):
    if z <= 0:
        return 1.0
    sq = math.sqrt(n)
    k1 = np.arange(int(math.floor((-n / z + 1) / 4)), int(math.floor((n / z - 1) / 4)) + 1)
    s1 = np.sum(norm.cdf((4 * k1 + 1) * z / sq) - norm.cdf((4 * k1 - 1) * z / sq))
    k2 = np.arange(int(math.floor((-n / z - 3) / 4)), int(math.floor((n / z - 1) / 4)) + 1)
    s2 = np.sum(norm.cdf((4 * k2 + 3) * z / sq) - norm.cdf((4 * k2 + 1) * z / sq))
    return 1.0 - float(s1) + float(s2)


def t_cusum(b):
    T = "Cumulative Sums"
    n = len(b)
    if n < 100:
        return _out(T, f"n={n} < 100")
    x = 2 * b.astype(np.int64) - 1
    zf = int(np.max(np.abs(np.cumsum(x))))
    zb = int(np.max(np.abs(np.cumsum(x[::-1]))))
    return _res(T, {"Cusum-F": _cusum_p(zf, n), "Cusum-B": _cusum_p(zb, n)}, f"zF={zf}, zB={zb}")


# 13 / 14: cykle błądzenia losowego ---------------------------------------------------
def excursion_cycles(b) -> tuple[np.ndarray, np.ndarray, int]:
    """S_1..S_n, numer cyklu każdego kroku, liczba cykli J (zgodnie z SP 800-22 §2.14/2.15).

    Cykl kończy się w każdym S_k = 0. Ostatni, niedokończony cykl (S_n != 0) zamyka
    dopisane zero; jeśli S_n = 0, dopisane zero nie tworzy dodatkowego cyklu.
    """
    s = np.cumsum(2 * b.astype(np.int64) - 1)
    zero = s == 0
    cycle = np.concatenate(([0], np.cumsum(zero)[:-1]))
    J = int(np.count_nonzero(zero)) + (0 if len(s) and s[-1] == 0 else 1)
    return s, cycle, J


def t_random_excursions(b, min_cycles: int = 500):
    T = "Random Excursions"
    n = len(b)
    if n < 1000 and min_cycles >= 500:
        return _out(T, f"n={n} za małe")
    s, cycle, J = excursion_cycles(b)
    if J < max(min_cycles, 0.005 * math.sqrt(n)):
        return {**_out(T, f"J={J} < 500 cykli – poza zakresem wg NIST"), "extra": {"J": J}}
    ps, per = {}, {}
    for x in (-4, -3, -2, -1, 1, 2, 3, 4):
        ax = abs(x)
        pk = [1 - 1 / (2 * ax)] + [1 / (4 * x * x) * (1 - 1 / (2 * ax)) ** (k - 1) for k in range(1, 5)]
        pk.append(1 / (2 * ax) * (1 - 1 / (2 * ax)) ** 4)
        pk = np.array(pk)
        visits = np.bincount(cycle[s == x], minlength=J)[:J]
        nu = np.bincount(np.minimum(visits, 5), minlength=6).astype(np.float64)
        chi2 = float(np.sum((nu - J * pk) ** 2 / (J * pk)))
        p = float(gammaincc(2.5, chi2 / 2.0))
        ps[f"RandExc(x={x:+d})"] = p
        per[x] = nu.tolist()
    return _res(T, ps, f"J={J}", {"J": J, "nu": per})


def t_random_excursions_variant(b, min_cycles: int = 500):
    T = "Random Excursions Variant"
    n = len(b)
    if n < 1000 and min_cycles >= 500:
        return _out(T, f"n={n} za małe")
    s, _, J = excursion_cycles(b)
    if J < max(min_cycles, 0.005 * math.sqrt(n)):
        return {**_out(T, f"J={J} < 500 cykli – poza zakresem wg NIST"), "extra": {"J": J}}
    ps = {}
    for x in range(-9, 10):
        if x == 0:
            continue
        xi = int(np.count_nonzero(s == x))
        ps[f"RandExcVar(x={x:+d})"] = float(erfc(abs(xi - J) / math.sqrt(2.0 * J * (4 * abs(x) - 2))))
    return _res(T, ps, f"J={J}", {"J": J})


TESTS = [
    t_frequency, t_block_frequency, t_runs, t_longest_run, t_rank, t_dft, t_nonoverlapping, t_overlapping,
    t_universal, t_serial, t_apen, t_cusum, t_random_excursions, t_random_excursions_variant,
]

IMPLEMENTED = [
    "Frequency (Monobit)", "Block Frequency", "Runs", "Longest Run of Ones", "Binary Matrix Rank",
    "DFT (Spectral)", "Non-overlapping Template (jeden szablon 000000001)", "Overlapping Template",
    "Maurer's Universal", "Serial", "Approximate Entropy", "Cumulative Sums", "Random Excursions",
    "Random Excursions Variant",
]


def run_battery(bits) -> list[dict]:
    bits = np.ascontiguousarray(bits, dtype=np.uint8)
    out = []
    for fn in TESTS:
        try:
            out.append(fn(bits))
        except Exception as exc:  # błąd implementacji nie może udawać wyniku
            out.append(_out(fn.__name__, f"błąd wykonania: {exc!r}"))
    return out


def summarize(battery: list[dict]) -> dict:
    npass = nfail = nout = 0
    for e in battery:
        if not e["applicable"]:
            nout += 1
            continue
        for p in e["ps"].values():
            if p >= ALPHA:
                npass += 1
            else:
                nfail += 1
    return {"passed_p_values": npass, "failed_p_values": nfail, "tests_out_of_range": nout,
            "tests_total": len(battery)}


def multi_sequence(bits, K: int = 100, n_sub: int = 12_000) -> dict:
    """Analiza wielosekwencyjna: proporcja zaliczonych + jednorodność wartości p (NIST §4.2)."""
    K_avail = len(bits) // n_sub
    K = min(K, K_avail)
    out = {"K": K, "n_sub": n_sub, "window": "kolejne, nienakładające się okna od początku strumienia",
           "results": {}}
    if K < 1:
        out["note"] = f"strumień za krótki ({len(bits)} bitów) na choćby jedno okno"
        return out
    seqs = np.asarray(bits[: K * n_sub], dtype=np.uint8).reshape(K, n_sub)
    coll: dict[str, list[float]] = {}
    tests: dict[str, str] = {}
    for i in range(K):
        for e in run_battery(seqs[i]):
            if not e["applicable"]:
                continue
            for lab, p in e["ps"].items():
                coll.setdefault(lab, []).append(p)
                tests[lab] = e["test"]
    p_hat = 1.0 - ALPHA
    for lab, ps in coll.items():
        ps = np.array(ps)
        Ke = len(ps)
        r = {"test": tests[lab], "K_effective": Ke}
        if Ke < 55:
            r.update({"applicable": False, "note": f"K_eff={Ke} < 55 – poza zakresem (NIST: min. 55 ciągów)"})
        else:
            prop = float(np.mean(ps >= ALPHA))
            low = p_hat - 3.0 * math.sqrt(p_hat * (1 - p_hat) / Ke)
            hist, _ = np.histogram(ps, bins=10, range=(0.0, 1.0))
            exp = Ke / 10.0
            chi2 = float(np.sum((hist - exp) ** 2 / exp))
            pu = float(gammaincc(9 / 2.0, chi2 / 2.0))
            r.update({"applicable": True, "proportion": prop, "prop_low": low, "prop_ok": prop >= low,
                      "hist": hist.tolist(), "uniformity_p": pu, "uniformity_ok": pu >= 0.0001})
        out["results"][lab] = r
    return out
