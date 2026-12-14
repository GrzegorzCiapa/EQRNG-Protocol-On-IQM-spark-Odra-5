"""Pełna analiza jednej kampanii (6.1–6.8)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import numpy as np

from ..backend import environment_info, utc_now
from ..layouts import qb_name
from ..roles import assign_roles, load_revealed_seed, role_names, role_permutations
from ..runner import _json_default
from . import report as R
from .bias import config_bias, configuration_effects, qb5_trace, role_stream_ones
from .blocks import block_report
from .correlations import pearson_matrix, serial_correlations
from .entropy import entropy_report
from .load import CampaignData, accepted_mask, load_campaign_data
from .nist_tests import IMPLEMENTED, SKIPPED, multi_sequence, run_battery, summarize
from .postprocess import PIPELINES, export_pool, sha256_condition_bytes
from .readout import pooled_marginals
from .stats import Z95, ones, wilson
from .timing import REQUIRED_BITS_PER_S, timing_report

N_RAW_SINGLE = 1_000_000
K_SEQ = 100
N_SUB = 12_000
SRC = "eqrng/analysis"


def build_streams(data: CampaignData, seed: bytes) -> dict:
    """Strumienie z losowymi rolami + strumienie o stałym przypisaniu do kubitu fizycznego."""
    n = data.n
    eq = data.eq_global_bits
    codes = data.eq_global_cfg
    words = np.zeros((len(eq), n), dtype=np.uint8)
    contains = {j: np.zeros(len(eq), dtype=bool) for j in range(5)}
    for ci, cid in enumerate(data.config_order):
        idx = codes == ci
        active = list(data.configs[cid].active)
        words[idx] = eq[idx][:, active]
        for j in active:
            contains[j] |= idx
    acc = (words.sum(axis=1) % 2) == 0
    words_acc = words[acc]
    perms = role_permutations(seed, len(words_acc), n)
    roles = assign_roles(words_acc, perms)
    phys_acc = {f"S_{qb_name(j)}": eq[acc & contains[j], j].astype(np.uint8) for j in range(5) if contains[j].any()}
    phys_all = {f"S_{qb_name(j)}": eq[contains[j], j].astype(np.uint8) for j in range(5) if contains[j].any()}
    return {"roles": roles, "phys_accepted": phys_acc, "phys_all": phys_all, "accepted_words": int(acc.sum()),
            "eq_shots": int(len(eq)), "perm_position_counts": np.bincount(perms[:, 0], minlength=n).tolist()}


def _pooled_bias(cfg_reports: list[dict], pooled_ro: dict) -> dict:
    acc: dict[str, dict] = {}
    for rep in cfg_reports:
        for r in rep["per_qubit"]:
            d = acc.setdefault(r["qubit"], {k: [0, 0] for k in ("H", "EQ_all", "EQ_rejected", "EQ_accepted")})
            for k in d:
                d[k][0] += r[k]["k"]
                d[k][1] += r[k]["n"]
    out = {}
    for q, d in sorted(acc.items()):
        e = {k: wilson(*v) for k, v in d.items()}
        p01, p10 = pooled_ro[q]["P(0|1)"], pooled_ro[q]["P(1|0)"]
        pp = 0.5 * (1 - p01["p"]) + 0.5 * p10["p"]
        se = 0.5 * math.sqrt(p01["se"] ** 2 + p10["se"] ** 2)
        e["pred"] = {"p": pp, "se": se, "lo": pp - Z95 * se, "hi": pp + Z95 * se}
        out[q] = e
    return out


def analyze_campaign(campaign_dir: Path, results_root: Path, secrets_dir: Path | None = None,
                     allow_incomplete: bool = False, log: Callable[[str], None] = print,
                     n_raw_single: int = N_RAW_SINGLE) -> dict:
    data = load_campaign_data(campaign_dir, require_complete=not allow_incomplete)
    camp = data.campaign
    out_dir = results_root / camp
    tdir, fdir = out_dir / "tables", out_dir / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    n = data.n
    H = R.Headline()
    res: dict = {"campaign": camp, "generated_utc": utc_now(), "environment": environment_info(),
                 "n_qubits": n, "checks": data.checks}
    log(f"[{camp}] paczki: {data.checks['batches_ok']}/{data.checks['batches_planned']}, "
        f"niezgodności zliczeń: {data.checks['counts_memory_mismatches']}, błędy dekodera: "
        f"{data.checks['decoder_failures']}")
    H.add("batches_ok", data.checks["batches_ok"], "paczki", "acquisition_log.csv", "load.load_campaign_data")
    H.add("batches_planned", data.checks["batches_planned"], "paczki", "campaign_manifest.json",
          "load.load_campaign_data")
    H.add("batches_with_calibration_change", len(data.checks["batches_with_calibration_change"]), "paczki",
          "batch_*.json.gz", "load.load_campaign_data")

    # 6.3 diagnostyka obciążenia
    cfg_reports = [config_bias(data, cfg) for cfg in data.configs.values()]
    pooled_ro = pooled_marginals({r["config"]: r["readout"] for r in cfg_reports})
    pooled_bias = _pooled_bias(cfg_reports, pooled_ro)
    res["readout_pooled"] = pooled_ro
    res["bias_pooled_by_qubit"] = pooled_bias
    res["configs"] = cfg_reports
    for q, d in pooled_ro.items():
        H.add(f"P01_{q}", d["P(0|1)"]["p"], "–", "batch_*.json.gz (B_k)", "readout.pooled_marginals",
              f"P(0|1) {q}, łącznie po konfiguracjach")
        H.add(f"P10_{q}", d["P(1|0)"]["p"], "–", "batch_*.json.gz (B_k)", "readout.pooled_marginals")
    for q, d in pooled_bias.items():
        for k in ("H", "EQ_all", "EQ_accepted"):
            H.add(f"ones_{k}_{q}", d[k]["p"], "udział", "batch_*.json.gz", "pipeline._pooled_bias")
        H.add(f"ones_pred_readout_{q}", d["pred"]["p"], "udział", "batch_*.json.gz", "pipeline._pooled_bias")

    # role (6.2)
    seed = load_revealed_seed(campaign_dir, data.manifest["roles_seed_sha256"], secrets_dir, camp)
    st = build_streams(data, seed)
    roles, phys_acc, phys_all = st["roles"], st["phys_accepted"], st["phys_all"]
    res["roles"] = {"seed_sha256": data.manifest["roles_seed_sha256"], "accepted_words": st["accepted_words"],
                    "eq_shots": st["eq_shots"], "S_pub_source_position_counts": st["perm_position_counts"],
                    "role_names": role_names(n)}
    role_ones = role_stream_ones(roles)
    res["role_stream_ones"] = role_ones
    for name, d in role_ones.items():
        H.add(f"ones_{name}", d["p"], "udział", "batch_*.json.gz + roles_seed_reveal.json", "bias.role_stream_ones")
    trace = qb5_trace(cfg_reports, role_ones)
    res["qb5_trace"] = trace
    for line in trace.get("verdict", []):
        log(f"[{camp}] trop QB5: {line}")
    ce = configuration_effects(data.batches, data.configs)
    res["configuration_effects"] = ce
    rs = ce["round_homogeneity_summary"]
    H.add("round_homogeneity_p_below_0_01", rs["n_p_below_0_01"], "testy", "batch_*.json.gz",
          "bias.configuration_effects", f"spośród {rs['n_tests']} par (konfiguracja, kubit)")
    for q, d in ce["between_configurations_controls"].items():
        H.add(f"between_config_dispersion_{q}", d["dispersion"], "chi2/df", "batch_*.json.gz",
              "bias.configuration_effects", f"p = {d['p_value']:.3g}, df = {d['df']}")
    log(f"[{camp}] stabilność w czasie: {rs['n_p_below_0_01']}/{rs['n_tests']} par (konfiguracja, kubit) "
        f"z p < 0,01 dla jednorodności rund; nadrozproszenie między konfiguracjami (chi2/df): "
        + ", ".join(f"{q} {d['dispersion']:.1f}" for q, d in ce["between_configurations_controls"].items()))

    # QBER
    qb_all = wilson(sum(r["qber"]["observed"]["k"] for r in cfg_reports),
                    sum(r["qber"]["observed"]["n"] for r in cfg_reports))
    res["qber_total"] = qb_all
    H.add("qber_total", qb_all["p"], "udział", "batch_*.json.gz", "bias.config_bias")

    # 6.4 testy
    all_streams = {**roles, **phys_acc}
    log(f"[{camp}] testy: {len(all_streams)} strumieni (długości: "
        + ", ".join(f"{k}={len(v)}" for k, v in all_streams.items()) + ")")
    single = {name: run_battery(s[:n_raw_single]) for name, s in all_streams.items()}
    res["nist_single"] = {name: {"n_bits": int(min(len(all_streams[name]), n_raw_single)), "results": b,
                                 "summary": summarize(b)} for name, b in single.items()}
    res["nist_multi"] = {name: multi_sequence(s, K_SEQ, N_SUB) for name, s in all_streams.items()}
    res["nist_meta"] = {"name": "wybrane testy oparte na NIST SP 800-22", "implemented": IMPLEMENTED,
                        "skipped": SKIPPED, "single_window": f"pierwsze {n_raw_single} bitów strumienia",
                        "multi_window": f"K <= {K_SEQ} kolejnych nienakładających się okien po {N_SUB} bitów od "
                                        "początku strumienia"}
    blocks = block_report(all_streams)
    res["block_frequency_12000"] = blocks
    for name, d in blocks["streams"].items():
        H.add(f"block12000_rejected_{name}", d["rejected"], "bloki", "batch_*.json.gz", "blocks.block_report",
              f"z {d['n_blocks']} bloków")

    # 6.5 przetwarzanie końcowe
    pp_res = {}
    for pname, fn in PIPELINES.items():
        outs = {name: fn(s) for name, s in roles.items()}
        pp_res[pname] = {"lengths": {k: int(len(v)) for k, v in outs.items()},
                         "single": {k: run_battery(v[:n_raw_single]) for k, v in outs.items()},
                         "multi": {k: multi_sequence(v, K_SEQ, N_SUB) for k, v in outs.items()},
                         "ones": {k: ones(v) for k, v in outs.items()}}
    res["postprocessing"] = pp_res
    private = {k: v for k, v in roles.items() if k.startswith("S_priv")}
    pool = export_pool(private, n, out_dir)
    res["pool"] = pool
    H.add("pool_bytes", pool["bytes"], "B", f"{out_dir.name}/pool_{n}q.bin", "postprocess.export_pool")
    res["entropy_mcv"] = entropy_report({**roles, **phys_acc})
    for name, d in res["entropy_mcv"]["streams"].items():
        if "H_min_per_bit_lower" in d:
            H.add(f"Hmin_MCV_{name}", d["H_min_per_bit_lower"], "bit/bit", "batch_*.json.gz", "entropy.mcv")

    # 6.6 korelacje
    corr_cfg = {}
    for cfg in data.configs.values():
        eq = data.eq_bits[cfg.id]
        acc = accepted_mask(eq, cfg.active)
        before = {qb_name(q): eq[:, q] for q in cfg.active}
        after = {qb_name(q): eq[acc, q] for q in cfg.active}
        corr_cfg[cfg.id] = {"before_selection": pearson_matrix(before), "after_selection": pearson_matrix(after)}
    res["correlations_physical_by_config"] = corr_cfg
    res["correlations_roles_after_selection"] = pearson_matrix(roles)
    res["correlations_physical_before_selection_pooled"] = {
        "note": "S_QB* ze wszystkich strzałów EQ; pary liczone na wspólnej długości (różne konfiguracje!) – tylko "
                "orientacyjnie; miarodajne są korelacje per konfiguracja", "n_streams": len(phys_all)}
    serial = serial_correlations(roles, 50)
    res["serial_correlations"] = serial
    pr = res["correlations_roles_after_selection"]
    for k, v in pr.items():
        H.add(f"pearson_{k}", v.get("pearson_r"), "–", "batch_*.json.gz", "correlations.pearson_matrix")

    # 6.7 czas i szybkości
    private_bits = int(sum(len(v) for v in private.values()))
    timing = timing_report(data.batches, st["eq_shots"], st["accepted_words"], private_bits, pool["bytes"], n)
    res["timing"] = timing
    if timing.get("wall_clock_s"):
        H.add("wall_clock_s", timing["wall_clock_s"], "s", "acquisition_log.csv", "timing.timing_report")
        H.add("pool_bits_per_s_wall", timing["rates_wall_clock"]["pool_bits_per_s"], "bit/s", "acquisition_log.csv",
              "timing.timing_report")
    if timing.get("server_execution_total_s"):
        H.add("server_execution_total_s", timing["server_execution_total_s"], "s", "batch_*.json.gz (timeline)",
              "timing.timing_report")
    H.add("required_bits_per_s", REQUIRED_BITS_PER_S, "bit/s", "-", "timing.REQUIRED_BITS_PER_S",
          "96 B / epokę, 10 Gb/s, rotacja co 1 GiB")

    # 6.8 tabele i wykresy
    res["tables"] = write_tables(res, data, tdir)
    res["figures"] = write_figures(res, data, fdir)
    with open(out_dir / "analysis.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, default=_json_default, indent=1)
    H.write(results_root / "headline.json", {"campaign": camp, "generated_utc": res["generated_utc"],
                                             "analysis_file": f"{camp}/analysis.json",
                                             "data_dir": str(campaign_dir)})
    log(f"[{camp}] zapisano {out_dir / 'analysis.json'}, tabele: {len(res['tables'])}, wykresy: {len(res['figures'])}")
    return res


# Tabele -------------------------------------------------------------------------------------

def write_tables(res: dict, data: CampaignData, tdir: Path) -> list[str]:
    camp = res["campaign"]
    lab = camp.lower().replace("_", "-")
    files = []

    def w(name: str, text: str):
        (tdir / name).write_text(text, encoding="utf-8")
        files.append(name)

    rows = [[q, R.fci(d["P(0|1)"]), R.fci(d["P(1|0)"]), R.fnum(d["P(0|1)"]["n"]), R.fnum(d["P(1|0)"]["n"])]
            for q, d in res["readout_pooled"].items()]
    w("readout.tex", R.latex_table(
        f"Brzegowe błędy odczytu na kubit fizyczny ze stanów bazowych, kampania {R.tex_escape(camp)} (95\\,\\% CI)",
        f"tab:{lab}-odczyt", ["Kubit", "$P(0|1)$", "$P(1|0)$", "$n$ (przyg. 1)", "$n$ (przyg. 0)"], rows))

    rows = [[q, R.fci(d["H"], pct=True), R.fci(d["EQ_all"], pct=True), R.fci(d["EQ_rejected"], pct=True),
             R.fci(d["EQ_accepted"], pct=True), R.fci(d["pred"], pct=True)]
            for q, d in res["bias_pooled_by_qubit"].items()]
    w("bias_per_qubit.tex", R.latex_table(
        f"Udział jedynek na kubit fizyczny, kampania {R.tex_escape(camp)} (95\\,\\% CI)", f"tab:{lab}-obciazenie",
        ["Kubit", "Kontrola H", "EQ wszystkie", "EQ odrzucone", "EQ przyjęte", "Przewidywanie z odczytu"], rows,
        note="Przewidywanie z odczytu: $p = 0{,}5(1-P(0|1)) + 0{,}5\\,P(1|0)$.", size="\\scriptsize"))

    rows = []
    for rep in res["configs"]:
        for r in rep["per_qubit"]:
            rows.append([rep["config"], r["qubit"], R.tex_escape(R.role_label(r["circuit_role"])),
                         str(r["cnot_position"] or "--"), R.fpct(r["H"]["p"]), R.fpct(r["EQ_all"]["p"]),
                         R.fpct(r["p_pred_readout"]["p"]), R.tex_escape(r["interpretation"])])
    w("bias_per_config.tex", R.latex_table(
        f"Obciążenie na kubit w każdej konfiguracji i interpretacja, kampania {R.tex_escape(camp)}",
        f"tab:{lab}-interpretacja", ["Konf.", "Kubit", "Rola", "Poz. CNOT", "H", "EQ", "Odczyt", "Interpretacja"],
        rows, note="Zgodność oceniana testem $z$ różnicy, $\\alpha = 0{,}01$.", size="\\scriptsize"))

    rows = []
    for rep in res["configs"]:
        q = rep["qber"]
        rows.append([rep["config"], R.fci(q["observed"], pct=True), R.fpct(q["model_readout_odd"]),
                     R.fpct(q["model_gate_sum_eps_cz"]) if q["model_gate_sum_eps_cz"] is not None else "--",
                     R.fpct(q["model_total"]) if q["model_total"] is not None else "--",
                     R.fpct(rep["readout_corrected_qber"]),
                     f"{rep['max_ones_word']['observed']} / {R.fnum(rep['max_ones_word']['predicted_from_readout'], 1)}"])
    w("qber.tex", R.latex_table(
        f"QBER (odsetek słów nieparzystych) i model, kampania {R.tex_escape(camp)}", f"tab:{lab}-qber",
        ["Konf.", "Zmierzony (95\\,\\% CI)", "Odczyt", "$\\sum\\varepsilon_{CZ}$", "Model razem", "Po korekcji",
         "Słowo $1\\ldots1$: zm. / przew."], rows, size="\\scriptsize"))

    tr = res["qb5_trace"]
    rows = []
    for key, title in (("by_physical_qubit_as_control", "kubit fizyczny (sterujący)"),
                       ("by_physical_qubit_all_roles", "kubit fizyczny (każda rola)"),
                       ("by_circuit_role", "rola w obwodzie"), ("by_cnot_position", "pozycja CNOT"),
                       ("by_random_role_stream", "losowa rola (przyjęte)")):
        for k, d in tr.get(key, {}).items():
            rows.append([title, R.tex_escape(R.role_label(k)), R.fci(d, pct=True),
                         R.fnum((0.5 - d["p"]) * 100, 2) + "\\,p.p.", R.fnum(d["n"])])
    w("qb5_trace.tex", R.latex_table(
        f"Trop QB5: udział jedynek w EQ według kubitu, roli i pozycji CNOT, kampania {R.tex_escape(camp)}",
        f"tab:{lab}-qb5", ["Grupowanie", "Grupa", "Udział jedynek (95\\,\\% CI)", "Niedobór", "$n$"], rows,
        note=R.tex_escape(" | ".join(tr.get("verdict", []))), size="\\scriptsize"))

    ce = res["configuration_effects"]
    rh = {(r["config"], r["qubit"]): r for r in ce["round_homogeneity"]}
    rows = [[R.tex_escape(r["controls"]), R.tex_escape(r["config"]), " $\\to$ ".join(R.tex_escape(q) for q in r["cnot_order"]),
             R.tex_escape(r["qubit"]), str(r["cnot_position"]), R.fpct(r["ones"]),
             R.fnum(r["deficit"] * 100, 2) + "\\,p.p.", R.fp(rh[(r["config"], r["qubit"])]["p_value"])]
            for r in ce["pair_order_table"]]
    rs = ce["round_homogeneity_summary"]
    disp = "; ".join(f"{q}: $\\chi^2/df$ = {R.fnum(d['dispersion'], 1)}, $p$ = {R.fp(d['p_value'])}"
                     for q, d in ce["between_configurations_controls"].items())
    w("configuration_effects.tex", R.latex_table(
        f"Udział jedynek kubitów sterujących według pary i kolejności CNOT, kampania {R.tex_escape(camp)}",
        f"tab:{lab}-konfiguracje", ["Para", "Konf.", "Kolejność CNOT", "Kubit", "Pozycja", "Jedynki", "Niedobór",
                                     "$p$ jednorodności rund"], rows,
        note=(f"Jednorodność rund: {rs['n_p_below_0_01']} z {rs['n_tests']} par (konfiguracja, kubit) z $p<0{{,}}01$. "
              f"Różnice między konfiguracjami: {disp}."), size="\\scriptsize"))

    b = res["block_frequency_12000"]
    rows = [[R.tex_escape(k), R.fnum(d["n_blocks"]), R.fnum(d["rejected"]), R.fnum(d["expected_rejected"], 1),
             R.fpct(d["ones_fraction"]), "tak" if d["in_range"] else "poza zakresem"]
            for k, d in b["streams"].items()]
    joint = b.get("private_rejected_when_public_passed", {})
    note = "; ".join(f"{R.tex_escape(k)}: {v['private_rejected_given_public_passed']} odrzuconych bloków prywatnych "
                     f"spośród {v['public_passed']}, w których $S_{{pub}}$ przeszedł" for k, v in joint.items())
    w("block_frequency.tex", R.latex_table(
        f"Test częstości w blokach po 12\\,000 bitów, kampania {R.tex_escape(camp)}", f"tab:{lab}-bloki",
        ["Strumień", "Bloki", "Odrzucone", "Oczekiwane", "Udział jedynek", "$\\geq 100$ bloków"], rows,
        note=note or None))

    w("nist_raw.tex", R.battery_table({k: v["results"] for k, v in res["nist_single"].items()},
                                      f"Wybrane testy oparte na NIST SP 800-22, strumienie surowe, kampania "
                                      f"{R.tex_escape(camp)}", f"tab:{lab}-nist-surowe"))
    rows = []
    for name, m in res["nist_multi"].items():
        rr = m.get("results", {})
        appl = [r for r in rr.values() if r.get("applicable")]
        rows.append([R.tex_escape(name), str(m["K"]), str(len(appl)),
                     str(sum(r["prop_ok"] for r in appl)), str(sum(r["uniformity_ok"] for r in appl)),
                     str(len(rr) - len(appl))])
    w("nist_multi.tex", R.latex_table(
        f"Analiza wielosekwencyjna (proporcja i jednorodność wartości $p$), kampania {R.tex_escape(camp)}",
        f"tab:{lab}-nist-multi", ["Strumień", "$K$", "Wartości $p$ ocenione", "Proporcja OK", "Jednorodność OK",
                                  "Poza zakresem"], rows,
        note=R.tex_escape(res["nist_meta"]["multi_window"]) + "; jednorodność wymaga $K \\geq 55$."))

    for i, (pname, d) in enumerate(res["postprocessing"].items(), start=1):
        w(f"nist_postproc_{i}.tex", R.battery_table(
            d["single"], f"Wybrane testy oparte na NIST SP 800-22 po przetwarzaniu: {R.tex_escape(pname)}, "
                         f"kampania {R.tex_escape(camp)}", f"tab:{lab}-nist-pp{i}"))

    rows = [[R.tex_escape(k), R.fnum(d.get("L", 0)), R.fnum(d.get("p_hat"), 5), R.fnum(d.get("H_min_per_bit_lower"), 5),
             R.fnum(d.get("H_min_per_512_block"), 1), "tak" if d.get("meets_320_per_512") else "nie"]
            for k, d in res["entropy_mcv"]["streams"].items()]
    w("entropy.tex", R.latex_table(
        f"Min-entropia – estymator MCV (SP 800-90B §6.3.1), kampania {R.tex_escape(camp)}", f"tab:{lab}-entropia",
        ["Strumień", "$L$", "$\\hat p$", "$H_{min}$ [bit/bit]", "$H$ na 512 bitów", "$\\geq 320$"], rows,
        note="Dolna granica (99\\,\\%). To nie jest pełna walidacja według SP 800-90B; haszowanie nie dowodzi "
             "pełnej entropii wyniku."))

    t = res["timing"]
    if t.get("n_batches"):
        def rate_rows(r: dict | None, label: str) -> list[str]:
            if not r:
                return [label, "--", "--", "--", "--", "--"]
            return [label, R.fnum(r["eq_shots_per_s"], 1), R.fnum(r["accepted_words_per_s"], 1),
                    R.fnum(r["private_bits_per_s"], 1), R.fnum(r["pool_bytes_per_s"], 2),
                    R.fnum(r["sessions_per_s_at_128B"], 3)]
        rows = [rate_rows(t["rates_wall_clock"], "czas rzeczywisty"),
                rate_rows(t["rates_server_execution"], "czas wykonania (serwer)"),
                rate_rows(t["rates_eq_only_wall_clock"], "tylko EQ, czas rzeczywisty"),
                rate_rows(t["rates_eq_only_server_execution"], "tylko EQ, czas wykonania")]
        wall = t["wall_clock_s"]
        exe = t["server_execution_total_s"]
        w("timing.tex", R.latex_table(
            f"Szybkości pozyskania, kampania {R.tex_escape(camp)}", f"tab:{lab}-szybkosc",
            ["Podstawa czasu", "Strzały EQ/s", "Słowa przyjęte/s", "Bity prywatne/s", "Pula [B/s]", "Sesje/s (128 B)"],
            rows, note=f"Czas rzeczywisty {R.fnum(wall, 1)} s, czas wykonania po stronie serwera "
                       f"{R.fnum(exe, 1) if exe else 'niedostępny'} s; zapotrzebowanie modelu: "
                       f"{R.fnum(REQUIRED_BITS_PER_S, 2)} bit/s.", size="\\scriptsize"))

    rows = []
    for cid, d in res["correlations_physical_by_config"].items():
        for pair, v in d["before_selection"].items():
            a = d["after_selection"][pair]
            rows.append([cid, R.tex_escape(pair.replace("~", " – ")), R.fnum(v.get("pearson_r"), 4),
                         R.fnum(a.get("pearson_r"), 4), R.fnum(v.get("r_band_95"), 4)])
    w("correlations.tex", R.latex_table(
        f"Korelacja Pearsona między kubitami przed i po selekcji parzystości, kampania {R.tex_escape(camp)}",
        f"tab:{lab}-korelacje", ["Konf.", "Para", "$r$ przed", "$r$ po", "$\\pm 1{,}96/\\sqrt{n}$ (przed)"], rows,
        size="\\scriptsize"))
    return files


def write_figures(res: dict, data: CampaignData, fdir: Path) -> list[str]:
    camp = res["campaign"]
    files = [R.plot_bias_per_qubit(res["bias_pooled_by_qubit"], fdir / "obciazenie_na_kubit.pdf",
                                   f"Obciążenie na kubit fizyczny – {camp}")]
    reps = res["configs"]
    worst = max(reps, key=lambda r: max(m["P(0|1)"]["p"] for m in r["readout"]["marginals"].values()))
    files.append(R.plot_confusion(worst["readout"], fdir / f"macierz_odczytu_{worst['config']}.pdf"))
    files.append(R.plot_qb5_trace(res["qb5_trace"], fdir / "trop_qb5.pdf"))
    files.append(R.plot_qber(reps, fdir / "qber_konfiguracje.pdf"))
    n = data.n
    hist = np.sum([np.array(r["eq_histogram"]) for r in reps], axis=0)
    files.append(R.plot_histogram(reps[0]["eq_histogram_labels"], hist, np.array(reps[0]["ideal_distribution"]),
                                  fdir / f"histogram_eq_{n}q.pdf", f"Histogram stanów EQ – {camp}"))
    if res["timing"].get("batch_times"):
        files.append(R.plot_batch_times(res["timing"], fdir / "czasy_paczek.pdf"))
    if res["serial_correlations"].get("acf"):
        files.append(R.plot_autocorr(res["serial_correlations"], fdir / "autokorelacja.pdf"))
    return files
