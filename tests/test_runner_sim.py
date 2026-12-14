"""Runner: zapis per paczka, dziennik, wznowienie, błędy sieci, kalibracja – na symulatorze."""

import gzip
import json

import pytest
import yaml

from eqrng.layouts import load_campaign
from eqrng.runner import CampaignRunner, CampaignStopped, _SimulatedCrash, read_log
from eqrng.simulator import SimExecutor

SMALL = {
    "campaign": "T_3q", "n_qubits": 3, "parity_qubit": "QB3", "shots_per_circuit": 64, "rounds": 2,
    "round_order_seed": 11, "max_circuits_per_job": None,
    "configurations": [{"id": "T01", "controls": ["QB1", "QB5"], "cnot_order": ["QB1", "QB5"]},
                       {"id": "T02", "controls": ["QB2", "QB4"], "cnot_order": ["QB4", "QB2"]}],
}


@pytest.fixture()
def small_cfg(tmp_path):
    p = tmp_path / "small.yaml"
    p.write_text(yaml.safe_dump(SMALL), encoding="utf-8")
    return load_campaign(p)


def make_runner(cc, ex, tmp_path, bcfg, p0, **kw):
    return CampaignRunner(cc, ex, bcfg, p0, tmp_path / "data", tmp_path / "secrets", log=lambda m: None, **kw)


def batch(tmp_path, i):
    with gzip.open(tmp_path / "data" / "T_3q" / f"batch_{i:04d}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def test_resume_after_stop(small_cfg, tmp_path, fast_bcfg, phase0_cfg):
    ex = SimExecutor(p01={4: 0.03}, cz_depolarizing=0.01)
    make_runner(small_cfg, ex, tmp_path, fast_bcfg, phase0_cfg).run(max_batches=2)
    rows = read_log(tmp_path / "data" / "T_3q" / "acquisition_log.csv")
    assert [int(r["batch_index"]) for r in rows] == [1, 2]
    man = json.loads((tmp_path / "data" / "T_3q" / "campaign_manifest.json").read_text(encoding="utf-8"))
    assert man["planned_batches"] == 4 and len(man["roles_seed_sha256"]) == 64
    assert "roles_seed_hex" not in json.dumps(man)
    qpy_before = (tmp_path / "data" / "T_3q" / "transpiled" / "circuits.qpy").read_bytes()

    make_runner(small_cfg, SimExecutor(p01={4: 0.03}), tmp_path, fast_bcfg, phase0_cfg).run()
    rows = read_log(tmp_path / "data" / "T_3q" / "acquisition_log.csv")
    assert [int(r["batch_index"]) for r in rows] == [1, 2, 3, 4]       # dopisane, nie nadpisane
    assert (tmp_path / "data" / "T_3q" / "transpiled" / "circuits.qpy").read_bytes() == qpy_before
    assert (tmp_path / "data" / "T_3q" / "roles_seed_reveal.json").exists()
    phase0_files = sorted(p.name.split("_")[1] for p in (tmp_path / "data" / "T_3q" / "phase0").glob("*.json.gz"))
    assert phase0_files == ["end", "resume", "start"]
    b = batch(tmp_path, 3)
    for key in ("job_id", "calibration_before", "calibration_after", "timestamps", "retries", "circuits"):
        assert key in b
    assert all(c["checks"]["counts_match_memory"] for c in b["circuits"])
    assert set(b["timestamps"]) == {"t_submit", "t_first_running", "t_done", "t_result"}
    assert b["timestamps"]["t_first_running"] is not None
    assert all(len(c["memory"]) == 64 for c in b["circuits"])
    assert [c["initial_layout"] for c in b["circuits"]][0] == [0, 1, 2, 3, 4]


def test_config_change_blocks_resume(small_cfg, tmp_path, fast_bcfg, phase0_cfg):
    make_runner(small_cfg, SimExecutor(), tmp_path, fast_bcfg, phase0_cfg).run(max_batches=1)
    small_cfg.shots_per_circuit = 65
    with pytest.raises(CampaignStopped):
        make_runner(small_cfg, SimExecutor(), tmp_path, fast_bcfg, phase0_cfg).prepare()


def test_pending_job_is_collected_not_resubmitted(small_cfg, tmp_path, fast_bcfg, phase0_cfg):
    ex = SimExecutor()
    with pytest.raises(_SimulatedCrash) as crash:
        make_runner(small_cfg, ex, tmp_path, fast_bcfg, phase0_cfg).run(crash_after_submit_of=2)
    job_id = str(crash.value)
    assert (tmp_path / "data" / "T_3q" / "pending" / "batch_0002.json.gz").exists()
    make_runner(small_cfg, ex, tmp_path, fast_bcfg, phase0_cfg).run()
    b = batch(tmp_path, 2)
    assert b["job_id"] == job_id and b["resumed_from_pending"]
    assert not (tmp_path / "data" / "T_3q" / "pending" / "batch_0002.json.gz").exists()


def test_network_errors_and_failed_job(small_cfg, tmp_path, fast_bcfg, phase0_cfg):
    # wysłanie 1 = Faza 0; 2 = paczka 1 (2 błędy odpytania); 3 = paczka 2 (ERROR -> wysłanie 4)
    ex = SimExecutor(poll_failures={2: 2}, failing_submissions=[3])
    make_runner(small_cfg, ex, tmp_path, fast_bcfg, phase0_cfg).run(max_batches=2)
    b1, b2 = batch(tmp_path, 1), batch(tmp_path, 2)
    assert len([e for e in b1["network_events"] if e["stage"] == "poll"]) == 2 and b1["n_retries"] == 0
    assert b2["n_retries"] == 1 and b2["retries"][0]["job_id"] != b2["job_id"]
    assert "ERROR" in b2["retries"][0]["reason"]


def test_calibration_change_flagged(small_cfg, tmp_path, fast_bcfg, phase0_cfg):
    ex = SimExecutor(calibration_change_at_submission=3)
    make_runner(small_cfg, ex, tmp_path, fast_bcfg, phase0_cfg).run(max_batches=3)
    flags = [batch(tmp_path, i)["calibration_changed"] for i in (1, 2, 3)]
    assert flags == [False, True, False]


def test_scrambled_bit_order_is_decoded(small_cfg, tmp_path, fast_bcfg, phase0_cfg):
    ex = SimExecutor(memory_positions=[2, 0, 4, 1, 3], p01={0: 0.02}, p10={0: 0.01})
    make_runner(small_cfg, ex, tmp_path, fast_bcfg, phase0_cfg).run()
    man = json.loads((tmp_path / "data" / "T_3q" / "campaign_manifest.json").read_text(encoding="utf-8"))
    assert man["decoder"]["positions"] == [2, 0, 4, 1, 3]
    assert not man["decoder"]["matches_qiskit_convention"]
    assert all(r["status"] == "ok" for r in read_log(tmp_path / "data" / "T_3q" / "acquisition_log.csv"))


def test_wrong_decoder_stops_campaign(small_cfg, tmp_path, fast_bcfg, phase0_cfg):
    ex = SimExecutor()
    r = make_runner(small_cfg, ex, tmp_path, fast_bcfg, phase0_cfg)
    r.prepare()
    ex.memory_positions = [0, 1, 2, 3, 4]       # kolejność bitów zmienia się po Fazie 0
    with pytest.raises(CampaignStopped):
        r.run()
    rows = read_log(tmp_path / "data" / "T_3q" / "acquisition_log.csv")
    assert rows[-1]["status"] == "decoder_fail"
    with pytest.raises(CampaignStopped):        # bez --allow-after-failure nie wznawia
        make_runner(small_cfg, SimExecutor(), tmp_path, fast_bcfg, phase0_cfg).run()
