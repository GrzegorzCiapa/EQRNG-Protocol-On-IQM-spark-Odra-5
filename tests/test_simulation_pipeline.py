"""Sekcja 7.2: pełny potok na symulatorze z wstrzykniętym błędem.

P(0|1) = 0,40 na QB5 i 0,05 na pozostałych, P(1|0) = 0,02, depolaryzacja CZ.
Faza 0 -> kampania A w trybie --quick -> analiza. Wymagania:
* odtworzenie wstrzykniętego P(0|1) z macierzy odczytu (+-0,02),
* wskazanie QB5 w diagnostyce 6.3.6,
* zbliżony udział jedynek w S_pub i S_priv przy losowych rolach.
"""

import json

import pytest

from eqrng.analysis.pipeline import analyze_campaign
from eqrng.analysis.stats import diff_test
from eqrng.cli_common import SIM_PRESETS
from eqrng.decode import Phase0Failure
from eqrng.layouts import load_campaign
from eqrng.runner import CampaignRunner, run_phase0
from eqrng.simulator import SimExecutor


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory, root):
    tmp = tmp_path_factory.mktemp("sim72")
    bcfg = {"poll_interval_s": 0, "retry_delay_s": 0, "max_status_retries": 3, "max_submit_retries": 3,
            "transpile": {"optimization_level": 1, "seed_transpiler": 1}}
    p0 = {"shots_per_circuit": 1000, "min_fraction": 0.9, "min_lift": 0.3, "max_crosstalk": 0.1}
    cc = load_campaign(root / "config" / "campaign_3q.yaml", quick=True)
    ex = SimExecutor(**SIM_PRESETS["injected"])
    CampaignRunner(cc, ex, bcfg, p0, tmp / "data", tmp / "secrets", phase0_criterion="identification",
                   log=lambda m: None).run()
    res = analyze_campaign(tmp / "data" / cc.campaign, tmp / "results", tmp / "secrets", log=lambda m: None)
    return tmp, res, ex, bcfg, p0


def test_strict_phase0_stops_with_injected_error(tmp_path, pipeline):
    _, _, _, bcfg, p0 = pipeline
    with pytest.raises(Phase0Failure):
        run_phase0(SimExecutor(**SIM_PRESETS["injected"]), p0, bcfg, tmp_path, "strict", "strict", lambda m: None)


def test_readout_recovered(pipeline):
    _, res, _, _, _ = pipeline
    ro = res["readout_pooled"]
    assert abs(ro["QB5"]["P(0|1)"]["p"] - 0.40) <= 0.02
    for q in ("QB1", "QB2", "QB3", "QB4"):
        assert abs(ro[q]["P(0|1)"]["p"] - 0.05) <= 0.02
    for q in ro:
        assert abs(ro[q]["P(1|0)"]["p"] - 0.02) <= 0.02


def test_qb5_identified(pipeline):
    _, res, _, _, _ = pipeline
    tr = res["qb5_trace"]
    assert tr["deficit_follows_QB5"] is True
    assert tr["cnot_position_effect_significant"] is False
    worst = max(tr["by_physical_qubit_as_control"].items(), key=lambda kv: kv[1]["deficit"])[0]
    assert worst == "QB5"
    rows = [r for c in res["configs"] for r in c["per_qubit"] if r["qubit"] == "QB5"]
    assert all(r["interpretation"] == "odczyt" for r in rows)


def test_random_roles_balance(pipeline):
    _, res, _, _, _ = pipeline
    ones = res["role_stream_ones"]
    names = list(ones)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = diff_test(ones[a]["p"], ones[a]["se"], ones[b]["p"], ones[b]["se"])
            assert d["p_value"] > 0.001, (a, b, d)
            assert abs(d["diff"]) < 0.02


def test_outputs_written(pipeline):
    tmp, res, _, _, _ = pipeline
    out = tmp / "results" / res["campaign"]
    assert (out / "analysis.json").exists() and (out / "pool_3q.bin").stat().st_size > 0
    assert len(list((out / "tables").glob("*.tex"))) >= 10
    assert len(list((out / "figures").glob("*.pdf"))) >= 6
    head = json.loads((tmp / "results" / "headline.json").read_text(encoding="utf-8"))
    vals = head["campaigns"][res["campaign"]]["values"]
    assert all({"key", "value", "unit", "source"} <= set(v) for v in vals)
    text = "".join(p.read_text(encoding="utf-8") for p in (out / "tables").glob("*.tex")).lower()
    for banned in ("chsh", "certyfikowan", "certified", "booktabs", "toprule"):
        assert banned not in text
    assert "\\rowcolor{tabnaglowek}" in text


def test_c4q_ols_confounding_flagged(root):
    from eqrng.analysis.bias import qb5_trace
    from eqrng.analysis.stats import wilson
    from eqrng.layouts import qb_name

    cc = load_campaign(root / "config" / "campaign_4q.yaml")
    n_shots = 10_000
    reports = []
    for ci, cfg in enumerate(cc.configurations):
        per_q = []
        has_qb5 = 4 in cfg.controls
        jitter = (ci - 3.5) * 0.0003
        for q in cfg.active:
            name = qb_name(q)
            # Symulacja efektu konfiguracji: QB4 ma znacznie większy niedobór tylko gdy QB5 jest wyłączony (C07/C08),
            # co w planie C_4q pokrywa się z pozycjami CNOT 1 i 3 (na pozycji 2 występują wyłącznie QB2 i QB4).
            if name == "QB4" and not has_qb5:
                deficit = 0.045 + jitter
            elif name in ("QB2", "QB4"):
                deficit = 0.015 + jitter
            else:
                deficit = 0.016 + jitter
            w = wilson(int(round((0.5 - deficit) * n_shots)), n_shots)
            per_q.append({
                "config": cfg.id, "qubit": name, "physical_index": q,
                "circuit_role": cfg.circuit_role(q), "cnot_position": cfg.cnot_position(q),
                "P(0|1)": wilson(300, n_shots), "P(1|0)": wilson(40, n_shots),
                "H": wilson(4900, n_shots), "EQ_all": w,
            })
        reports.append({"config": cfg.id, "per_qubit": per_q})

    tr = qb5_trace(reports)
    reg = tr["regression_deficit_controls"]
    assert reg["design_balanced"] is False
    assert reg["confounded_positions"] == {"2": ["QB2", "QB4"]}
    assert tr["cnot_position_design_confounded"] is True
    assert tr["cnot_position_raw_ols_p_below_0_01"] is True
    assert tr["cnot_position_effect_significant"] is False
    assert any("uwikłanej" in v for v in tr["verdict"])
