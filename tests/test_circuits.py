import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from scipy.stats import chisquare

from eqrng.circuits import basis_circuit, eqrng_circuit, expected_cz, h_control_circuit, phase0_circuits
from eqrng.decode import BitMap, decode, word_index
from eqrng.layouts import config_from_dict, job_pattern, load_campaign
from eqrng.transpile_fixed import CircuitSpec, TranspileAssertionError, check_transpiled, transpile_fixed

QISKIT_MAP = BitMap((4, 3, 2, 1, 0))


def cfg3():
    return config_from_dict({"id": "T", "controls": ["QB4", "QB5"], "cnot_order": ["QB5", "QB4"]})


def test_eqrng_gate_counts():
    cfg = cfg3()
    qc = eqrng_circuit(cfg)
    ops = qc.count_ops()
    assert ops["h"] == 2 and ops["cx"] == 2 and ops["measure"] == 3
    cx = [tuple(qc.find_bit(q).index for q in i.qubits) for i in qc.data if i.operation.name == "cx"]
    assert cx == [(4, 2), (3, 2)]                     # kolejność z konfiguracji
    meas = {qc.find_bit(i.qubits[0]).index: qc.find_bit(i.clbits[0]).index for i in qc.data
            if i.operation.name == "measure"}
    assert meas == {2: 2, 3: 3, 4: 4}                 # kubit j -> bit j


def test_basis_and_h_circuits():
    cfg = cfg3()
    qc = basis_circuit(cfg, 0b101)                   # active = (2,3,4): bit0->QB3, bit2->QB5
    xs = sorted(qc.find_bit(i.qubits[0]).index for i in qc.data if i.operation.name == "x")
    assert xs == [2, 4]
    assert h_control_circuit(cfg).count_ops()["h"] == 3


@pytest.mark.parametrize("cfgfile", ["campaign_3q.yaml", "campaign_4q.yaml", "campaign_5q.yaml"])
def test_transpile_fixed_all_configs(root, fake_backend, cfgfile):
    cc = load_campaign(root / "config" / cfgfile)
    specs = []
    for cfg in cc.configurations:
        for kind, idx in {(k, i) for k, i in job_pattern(cfg) if k != "EQ" or i == 0}:
            c = {"EQ": eqrng_circuit, "B": basis_circuit}.get(kind)
            qc = c(cfg, idx) if c else h_control_circuit(cfg)
            specs.append(CircuitSpec(f"{cfg.id}/{kind}/{idx}", qc, cfg.active, expected_cz(kind, cfg.n)))
    circuits, records = transpile_fixed(specs, fake_backend)
    for r in records:
        assert r["initial_layout"] == [0, 1, 2, 3, 4] == r["final_layout"]
        assert "swap" not in r["count_ops"]
        assert all("QB3" in pair for pair in r["cz_pairs"])
        assert "OPENQASM 3" in r["qasm3"]


def test_assertions_catch_bad_circuits(fake_backend):
    cfg = cfg3()
    bad = QuantumCircuit(5, 5)
    bad.cz(0, 1)                                     # para bez QB3
    bad.measure([2, 3, 4], [2, 3, 4])
    with pytest.raises(TranspileAssertionError):
        check_transpiled(bad, CircuitSpec("bad", bad, cfg.active, 0))
    wrong_bit = QuantumCircuit(5, 5)
    wrong_bit.measure([2, 3, 4], [2, 4, 3])          # pomiar do cudzego bitu
    with pytest.raises(TranspileAssertionError):
        check_transpiled(wrong_bit, CircuitSpec("wb", wrong_bit, cfg.active, 0))
    eq = eqrng_circuit(cfg)
    with pytest.raises(TranspileAssertionError):     # zła oczekiwana liczba CZ
        transpile_fixed([CircuitSpec("eq", eq, cfg.active, 1)], fake_backend)


@pytest.mark.parametrize("controls,order", [(["QB1", "QB2"], ["QB2", "QB1"]),
                                            (["QB1", "QB2", "QB5"], ["QB5", "QB1", "QB2"]),
                                            (["QB1", "QB2", "QB4", "QB5"], ["QB4", "QB5", "QB1", "QB2"])])
def test_eqrng_ideal_only_even_words_uniform(fake_backend, controls, order):
    cfg = config_from_dict({"id": "U", "controls": controls, "cnot_order": order})
    (tqc,), _ = transpile_fixed([CircuitSpec("u", eqrng_circuit(cfg), cfg.active, cfg.n - 1)], fake_backend)
    res = AerSimulator().run(tqc, shots=16000, memory=True, seed_simulator=7).result()
    bits = decode(res.get_memory(), QISKIT_MAP)
    words = word_index(bits, cfg.active)
    hist = np.bincount(words, minlength=2 ** cfg.n)
    odd = [k for k in range(2 ** cfg.n) if bin(k).count("1") % 2]
    even = [k for k in range(2 ** cfg.n) if not bin(k).count("1") % 2]
    assert hist[odd].sum() == 0
    assert chisquare(hist[even]).pvalue > 0.001


def test_phase0_circuits():
    cs = phase0_circuits()
    assert len(cs) == 6
    assert cs[0].count_ops().get("x", 0) == 0
    for j, c in enumerate(cs[1:]):
        xs = [c.find_bit(i.qubits[0]).index for i in c.data if i.operation.name == "x"]
        assert xs == [j] and c.count_ops()["measure"] == 5
