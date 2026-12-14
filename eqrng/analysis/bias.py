"""Diagnostyka obciążenia (6.3): na kubit fizyczny, przed/po selekcji, model odczytu, trop QB5, QBER."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import nnls
from scipy.stats import t as student_t

from ..layouts import QUBIT_NAMES, Configuration, qb_name

QUBIT_INDEX = {q: i for i, q in enumerate(QUBIT_NAMES)}
from .load import CampaignData, accepted_mask
from .readout import confusion, readout_report
from .stats import Z95, consistent, diff_test, ones, wilson

ALPHA_CONSISTENCY = 0.01


def ideal_eq_distribution(n: int) -> np.ndarray:
    k = np.arange(2 ** n)
    even = np.array([bin(x).count("1") % 2 == 0 for x in k])
    return even / even.sum()


def predicted_measured(conf: np.ndarray, p_ideal: np.ndarray) -> np.ndarray:
    """q[m] = sum_k p[k] P(m|k)."""
    return p_ideal @ conf


def corrected_distribution(conf: np.ndarray, q_obs: np.ndarray) -> np.ndarray:
    """min ||A p - q|| przy p >= 0, sum p = 1 (A[m,k] = P(m|k)); NNLS z silnie ważonym wierszem sumy."""
    A = conf.T
    lam = 1e3
    A_aug = np.vstack([A, lam * np.ones((1, A.shape[1]))])
    q_aug = np.concatenate([q_obs, [lam]])
    p, _ = nnls(A_aug, q_aug, maxiter=10_000)
    s = p.sum()
    return p / s if s > 0 else p


def interpret(eq: dict, h: dict, pred: dict) -> str:
    h_pred = consistent(h["p"], h["se"], pred["p"], pred["se"], ALPHA_CONSISTENCY)
    eq_h = consistent(eq["p"], eq["se"], h["p"], h["se"], ALPHA_CONSISTENCY)
    eq_pred = consistent(eq["p"], eq["se"], pred["p"], pred["se"], ALPHA_CONSISTENCY)
    half = consistent(eq["p"], eq["se"], 0.5, 0.0, ALPHA_CONSISTENCY)
    if h_pred and eq_h and eq_pred:
        return "brak istotnego obciążenia" if half else "odczyt"
    if h_pred and not eq_pred:
        return "bramki CZ / splątanie"
    if not h_pred:
        return "obrót H / kalibracja kubitu"
    return "niejednoznaczne"


def config_bias(data: CampaignData, cfg: Configuration) -> dict:
    n = cfg.n
    counts = data.basis_counts[cfg.id]
    ro = readout_report(cfg, counts)
    conf = confusion(counts)
    eq = data.eq_bits[cfg.id]
    hb = data.h_bits[cfg.id]
    acc = accepted_mask(eq, cfg.active)
    rows = []
    for i, q in enumerate(cfg.active):
        name = qb_name(q)
        m = ro["marginals"][name]
        p01, p10 = m["P(0|1)"], m["P(1|0)"]
        pp = 0.5 * (1 - p01["p"]) + 0.5 * p10["p"]
        pse = 0.5 * math.sqrt(p01["se"] ** 2 + p10["se"] ** 2)
        pred = {"p": pp, "se": pse, "lo": pp - Z95 * pse, "hi": pp + Z95 * pse}
        r_h, r_all = ones(hb[:, q]), ones(eq[:, q])
        r_rej, r_acc = ones(eq[~acc, q]), ones(eq[acc, q])
        rows.append({
            "config": cfg.id, "qubit": name, "physical_index": q, "circuit_role": cfg.circuit_role(q),
            "cnot_position": cfg.cnot_position(q), "P(0|1)": p01, "P(1|0)": p10,
            "H": r_h, "EQ_all": r_all, "EQ_rejected": r_rej, "EQ_accepted": r_acc, "p_pred_readout": pred,
            "EQ_minus_H": diff_test(r_all["p"], r_all["se"], r_h["p"], r_h["se"]),
            "H_minus_pred": diff_test(r_h["p"], r_h["se"], pp, pse),
            "EQ_minus_pred": diff_test(r_all["p"], r_all["se"], pp, pse),
            "interpretation": interpret(r_all, r_h, pred),
        })

    K = 2 ** n
    words = np.zeros(len(eq), dtype=np.int64)
    for i, q in enumerate(cfg.active):
        words |= eq[:, q].astype(np.int64) << i
    hist = np.bincount(words, minlength=K)
    N = int(hist.sum())
    q_obs = hist / N if N else hist.astype(float)
    p_ideal = ideal_eq_distribution(n)
    q_pred = predicted_measured(conf, p_ideal)
    p_corr = corrected_distribution(conf, q_obs)
    odd = np.array([bin(x).count("1") % 2 == 1 for x in range(K)])
    corrected_ones = {qb_name(q): float(sum(p_corr[k] for k in range(K) if (k >> i) & 1))
                      for i, q in enumerate(cfg.active)}

    eps = []
    for b in data.batches:
        if b["config_id"] != cfg.id:
            continue
        vals = list(b["cz_error"].values())
        if vals and all(v is not None for v in vals):
            eps.append(sum(vals))
    gate_term = float(np.mean(eps)) if eps else None
    readout_odd = float(q_pred[odd].sum())
    all_ones = K - 1
    return {
        "config": cfg.id, "description": cfg.describe(), "readout": ro, "per_qubit": rows,
        "eq_shots": N, "eq_accepted": int(acc.sum()), "eq_histogram": hist.tolist(),
        "eq_histogram_labels": [format(k, f"0{n}b")[::-1] for k in range(K)],
        "eq_histogram_label_note": "etykieta = bity active[0..n-1] od lewej",
        "ideal_distribution": p_ideal.tolist(), "predicted_from_readout": q_pred.tolist(),
        "readout_corrected_distribution": p_corr.tolist(),
        "readout_corrected_ones_fraction": corrected_ones,
        "readout_corrected_qber": float(p_corr[odd].sum()),
        "qber": {
            "observed": wilson(int(hist[odd].sum()), N),
            "model_readout_odd": readout_odd,
            "model_gate_sum_eps_cz": gate_term,
            "model_total": readout_odd + gate_term if gate_term is not None else None,
            "model_note": "odczyt: P(nieparzysta liczba błędów) z pełnej macierzy odczytu; bramki: suma eps_CZ = "
                          "1 - F_CZ na użytych parach z kalibracji przed paczką, średnio po paczkach",
        },
        "max_ones_word": {"label": "1" * n, "observed": int(hist[all_ones]),
                          "predicted_from_readout": float(N * q_pred[all_ones])},
    }


# Trop QB5 --------------------------------------------------------------------------

def _pooled(rows: list[dict], key: str = "EQ_all") -> dict:
    k = sum(r[key]["k"] for r in rows)
    n = sum(r[key]["n"] for r in rows)
    w = wilson(k, n)
    return {**w, "deficit": 0.5 - w["p"], "n_rows": len(rows)}


def _ols(y: np.ndarray, X: np.ndarray, names: list[str]) -> dict:
    n, p = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - p
    if dof <= 0:
        return {"note": f"za mało obserwacji (n={n}, parametry={p})"}
    s2 = float(resid @ resid / dof)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    tval = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    pval = 2 * student_t.sf(np.abs(tval), dof)
    return {"n_obs": n, "dof": dof, "residual_sd": math.sqrt(s2),
            "coefficients": {nm: {"beta": float(b), "se": float(s), "t": float(t), "p_value": float(pv)}
                             for nm, b, s, t, pv in zip(names, beta, se, tval, pval)}}


def qb5_trace(config_reports: list[dict], role_stream_ones: dict | None = None) -> dict:
    rows = [r for rep in config_reports for r in rep["per_qubit"]]
    controls = [r for r in rows if r["circuit_role"] == "sterujacy"]
    by_qubit = {q: _pooled([r for r in rows if r["qubit"] == q]) for q in sorted({r["qubit"] for r in rows})}
    by_qubit_controls = {q: _pooled([r for r in controls if r["qubit"] == q])
                         for q in sorted({r["qubit"] for r in controls})}
    by_role = {role: _pooled([r for r in rows if r["circuit_role"] == role])
               for role in sorted({r["circuit_role"] for r in rows})}
    by_pos = {str(p): _pooled([r for r in controls if r["cnot_position"] == p])
              for p in sorted({r["cnot_position"] for r in controls})}
    by_qubit_H = {q: _pooled([r for r in rows if r["qubit"] == q], "H") for q in by_qubit}

    out: dict = {"by_physical_qubit_all_roles": by_qubit, "by_physical_qubit_as_control": by_qubit_controls,
                 "by_circuit_role": by_role, "by_cnot_position": by_pos, "by_physical_qubit_H_control": by_qubit_H,
                 "rows": [{"config": r["config"], "qubit": r["qubit"], "circuit_role": r["circuit_role"],
                           "cnot_position": r["cnot_position"], "ones_EQ_all": r["EQ_all"]["p"],
                           "deficit": 0.5 - r["EQ_all"]["p"], "ones_H": r["H"]["p"],
                           "P(0|1)": r["P(0|1)"]["p"], "P(1|0)": r["P(1|0)"]["p"]} for r in rows]}
    if role_stream_ones:
        out["by_random_role_stream"] = role_stream_ones

    qb5 = [r for r in controls if r["qubit"] == "QB5"]
    other = [r for r in controls if r["qubit"] != "QB5"]
    if qb5 and other:
        a, b = _pooled(qb5), _pooled(other)
        pooled = diff_test(b["p"], b["se"], a["p"], a["se"])
        d5 = np.array([0.5 - r["EQ_all"]["p"] for r in qb5])
        do = np.array([0.5 - r["EQ_all"]["p"] for r in other])
        welch = None
        if len(d5) > 1 and len(do) > 1:
            from scipy.stats import ttest_ind
            tt = ttest_ind(d5, do, equal_var=False)
            welch = {"t": float(tt.statistic), "p_value": float(tt.pvalue), "mean_deficit_QB5": float(d5.mean()),
                     "mean_deficit_others": float(do.mean())}
        out["QB5_vs_other_controls"] = {"pooled_deficit_QB5": a["deficit"], "pooled_deficit_others": b["deficit"],
                                        "difference_test": pooled, "welch_per_config": welch}

    # regresja: niedobór ~ kubit fizyczny + pozycja CNOT (tylko kubity sterujące)
    confounded_positions: dict[str, list[str]] = {}
    if controls:
        qubits = sorted({r["qubit"] for r in controls})
        positions = sorted({r["cnot_position"] for r in controls})
        crosstab = {q: {str(p): sum(1 for r in controls if r["qubit"] == q and r["cnot_position"] == p)
                        for p in positions} for q in qubits}
        cell_counts = [c for d in crosstab.values() for c in d.values()]
        balanced = bool(cell_counts and len(set(cell_counts)) == 1 and cell_counts[0] > 0)
        confounded_positions = {
            str(p): [q for q in qubits if crosstab[q][str(p)] > 0]
            for p in positions
            if any(crosstab[q][str(p)] == 0 for q in qubits)
        }
        names = ["const"] + [f"kubit={q}" for q in qubits[1:]] + [f"pozycja_CNOT={p}" for p in positions[1:]]
        X = np.array([[1.0] + [float(r["qubit"] == q) for q in qubits[1:]]
                      + [float(r["cnot_position"] == p) for p in positions[1:]] for r in controls])
        y = np.array([0.5 - r["EQ_all"]["p"] for r in controls])
        reg = _ols(y, X, names)
        reg["reference"] = f"kubit={qubits[0]}, pozycja_CNOT={positions[0]}"
        reg["qubit_position_counts"] = crosstab
        reg["design_balanced"] = balanced
        reg["confounded_positions"] = confounded_positions
        out["regression_deficit_controls"] = reg

    def _fpl(val: float, fmt: str) -> str:
        return format(val, fmt).replace(".", ",")

    verdict = []
    q5 = out.get("QB5_vs_other_controls")
    if q5:
        # strzały w obrębie konfiguracji nie są niezależne względem efektu konfiguracji (nadrozproszenie),
        # więc istotność wymaga też testu Welcha na poziomie konfiguracji
        p_pool = q5["difference_test"]["p_value"]
        p_welch = q5["welch_per_config"]["p_value"] if q5["welch_per_config"] else p_pool
        sig = p_pool < 0.01 and p_welch < 0.01
        larger = q5["pooled_deficit_QB5"] > q5["pooled_deficit_others"]
        if sig and larger:
            head = "niedobór jedynek QB5 jako kubitu sterującego istotnie większy niż pozostałych"
        elif sig:
            head = "niedobór jedynek QB5 jako kubitu sterującego istotnie mniejszy niż pozostałych"
        else:
            head = "brak istotnej różnicy niedoboru QB5 względem pozostałych kubitów sterujących"
        verdict.append(f"{head} (QB5: {_fpl(q5['pooled_deficit_QB5'], '+.4f')}, pozostałe: "
                       f"{_fpl(q5['pooled_deficit_others'], '+.4f')}; p łączone = {_fpl(p_pool, '.2e')}, "
                       f"p Welcha po konfiguracjach = {_fpl(p_welch, '.2e')})")
        out["deficit_follows_QB5"] = bool(sig and larger)
    reg = out.get("regression_deficit_controls", {})
    pos_coefs = {k: v for k, v in reg.get("coefficients", {}).items() if k.startswith("pozycja_CNOT=")}
    out["cnot_position_design_confounded"] = bool(confounded_positions)
    if pos_coefs:
        sig_all = [k.split("=", 1)[1] for k, v in pos_coefs.items() if v["p_value"] < 0.01]
        sig_unconf = [p for p in sig_all if p not in confounded_positions]
        out["cnot_position_raw_ols_p_below_0_01"] = bool(sig_all)
        out["cnot_position_effect_significant"] = bool(sig_unconf)
        if sig_unconf:
            verdict.append("istotny efekt pozycji w kolejności CNOT (p < 0,01)")
        elif sig_all:
            details = ", ".join(
                f"poz. {p} ({'/'.join(confounded_positions[p])}, p = {_fpl(pos_coefs[f'pozycja_CNOT={p}']['p_value'], '.4f')})"
                for p in sig_all
            )
            verdict.append(f"brak jednoznacznego efektu pozycji CNOT – p < 0,01 wyłącznie dla pozycji uwikłanej "
                           f"z podzbiorem kubitów: {details}; dla pozycji nieuwikłanych p >= 0,01")
        else:
            verdict.append("brak istotnego efektu pozycji w kolejności CNOT (p >= 0,01)")
    out["verdict"] = verdict
    return out


def configuration_effects(batches: list[dict], configs: dict) -> dict:
    """Czy udział jedynek zależy od konfiguracji i czy jest stały w czasie.

    * jednorodność rund: dla każdej pary (konfiguracja, kubit) test chi^2 proporcji między paczkami,
    * jednorodność konfiguracji: dla każdego kubitu sterującego test chi^2 proporcji między konfiguracjami,
    * nadrozproszenie: chi^2/df między konfiguracjami; > 1 oznacza, że testy z łączonymi strzałami
      (zakładające niezależne strzały) zawyżają istotność, a rozstrzygają testy na poziomie konfiguracji,
    * tabela para x kolejność: niedobór każdego kubitu sterującego w obu kolejnościach CNOT.
    """
    from scipy.stats import chi2, kstest

    def homogeneity(k: np.ndarray, n: np.ndarray) -> dict:
        pbar = k.sum() / n.sum()
        stat = float((((k - n * pbar) ** 2) / (n * pbar * (1 - pbar))).sum())
        df = len(k) - 1
        return {"chi2": stat, "df": df, "p_value": float(chi2.sf(stat, df)) if df > 0 else None,
                "dispersion": stat / df if df > 0 else None, "p_pooled": float(pbar)}

    per_cfg_q: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
    for b in batches:
        for q, k in b.get("eq_ones", {}).items():
            per_cfg_q.setdefault((b["config_id"], q), []).append((b["round"], k, b["eq_shots"]))
    rounds = []
    for (cid, q), lst in sorted(per_cfg_q.items()):
        lst.sort()
        k = np.array([x[1] for x in lst]); n = np.array([x[2] for x in lst])
        h = homogeneity(k, n)
        rounds.append({"config": cid, "qubit": q, "ones_by_round": (k / n).tolist(), **h})
    pv = [r["p_value"] for r in rounds if r["p_value"] is not None]
    round_summary = {"n_tests": len(pv), "n_p_below_0_01": int(sum(p < 0.01 for p in pv)),
                     "ks_uniform_p": float(kstest(pv, "uniform").pvalue) if len(pv) > 2 else None}

    between = {}
    for q in sorted({q for (_, q) in per_cfg_q}):
        cids = [c for c in configs if (c, q) in per_cfg_q and configs[c].circuit_role(QUBIT_INDEX[q]) == "sterujacy"]
        if len(cids) < 2:
            continue
        k = np.array([sum(x[1] for x in per_cfg_q[(c, q)]) for c in cids])
        n = np.array([sum(x[2] for x in per_cfg_q[(c, q)]) for c in cids])
        between[q] = {"configs": cids, "ones": (k / n).tolist(), **homogeneity(k, n)}

    pair_order = []
    for c in configs.values():
        ctrl = tuple(sorted(QUBIT_NAMES[i] for i in c.controls))
        for i in c.controls:
            q = QUBIT_NAMES[i]
            lst = per_cfg_q.get((c.id, q))
            if not lst:
                continue
            k = sum(x[1] for x in lst); n = sum(x[2] for x in lst)
            pair_order.append({"controls": "+".join(ctrl), "config": c.id,
                               "cnot_order": [QUBIT_NAMES[j] for j in c.cnot_order], "qubit": q,
                               "cnot_position": c.cnot_position(i), "ones": k / n, "deficit": 0.5 - k / n, "n": n})
    return {"round_homogeneity": rounds, "round_homogeneity_summary": round_summary,
            "between_configurations_controls": between, "pair_order_table": pair_order}


def role_stream_ones(streams: dict[str, np.ndarray]) -> dict:
    return {name: ones(bits) for name, bits in streams.items()}
