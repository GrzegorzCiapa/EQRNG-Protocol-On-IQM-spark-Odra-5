from collections import Counter

import pytest

from eqrng.layouts import build_plan, config_from_dict, job_pattern, load_campaign, round_orders, split_pattern


@pytest.mark.parametrize("name,n_cfg,rounds,per_job,eq_per_job", [
    ("campaign_3q.yaml", 12, 6, 18, 9),
    ("campaign_5q.yaml", 4, 5, 66, 33),
    ("campaign_4q.yaml", 8, 5, 34, 17),
])
def test_campaign_sizes(root, name, n_cfg, rounds, per_job, eq_per_job):
    cc = load_campaign(root / "config" / name)
    assert len(cc.configurations) == n_cfg
    assert cc.rounds == rounds
    plan = build_plan(cc)
    assert len(plan) == n_cfg * rounds
    for b in plan:
        assert len(b.circuits) == per_job
        assert sum(1 for k, _ in b.circuits if k == "EQ") == eq_per_job
        assert sum(1 for k, _ in b.circuits if k == "B") == 2 ** cc.n_qubits
        assert sum(1 for k, _ in b.circuits if k == "H") == 1


def test_campaign_a_shot_budget(root):
    cc = load_campaign(root / "config" / "campaign_3q.yaml")
    plan = build_plan(cc)
    total = sum(len(b.circuits) for b in plan) * cc.shots_per_circuit
    eq = sum(sum(1 for k, _ in b.circuits if k == "EQ") for b in plan) * cc.shots_per_circuit
    assert total == 2_592_000
    assert eq == 1_296_000


def test_campaign_a_covers_all_pairs_and_orders(root):
    cc = load_campaign(root / "config" / "campaign_3q.yaml")
    pairs = Counter(frozenset(c.controls) for c in cc.configurations)
    assert len(pairs) == 6 and set(pairs.values()) == {2}
    orders = {c.cnot_order for c in cc.configurations}
    assert len(orders) == 12


def test_round_robin_each_config_once_per_round(root):
    cc = load_campaign(root / "config" / "campaign_3q.yaml")
    orders = round_orders(cc)
    ids = sorted(c.id for c in cc.configurations)
    for o in orders:
        assert sorted(o) == ids
    assert orders == round_orders(cc)          # deterministyczne z ziarna
    assert len({tuple(o) for o in orders}) > 1  # kolejność losowana w każdej rundzie


def test_pattern_interleaving():
    cfg = config_from_dict({"id": "X", "controls": ["QB1", "QB2"], "cnot_order": ["QB1", "QB2"]})
    p = job_pattern(cfg)
    assert [k for k, _ in p[:4]] == ["EQ", "B", "EQ", "B"]
    assert p[-2:] == [("EQ", 8), ("H", 0)]
    parts = split_pattern(p, 7)
    assert sum(len(x) for x in parts) == len(p)
    assert all(x[0][0] == "EQ" for x in parts)
    assert [c for part in parts for c in part] == p


def test_quick_mode(root):
    cc = load_campaign(root / "config" / "campaign_3q.yaml", quick=True)
    assert cc.rounds == 1 and cc.shots_per_circuit == 200 and cc.campaign.endswith("_quick")


@pytest.mark.parametrize("bad", [
    {"id": "X", "controls": ["QB3", "QB1"], "cnot_order": ["QB3", "QB1"]},
    {"id": "X", "controls": ["QB1", "QB1"], "cnot_order": ["QB1", "QB1"]},
    {"id": "X", "controls": ["QB1", "QB2"], "cnot_order": ["QB1", "QB4"]},
])
def test_invalid_configs(bad):
    with pytest.raises(ValueError):
        config_from_dict(bad)
