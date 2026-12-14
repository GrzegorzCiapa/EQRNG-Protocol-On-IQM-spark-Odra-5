import numpy as np
import pytest

from eqrng.decode import BitMap, Phase0Failure, basis_check, counts_match_memory, decode, derive_bitmap, word_index
from eqrng.layouts import config_from_dict


def synth_phase0(positions, p01=0.0, p10=0.0, shots=1000, seed=0):
    """Syntetyczne wyniki Fazy 0 dla zadanej mapy kubit->pozycja i błędów odczytu."""
    rng = np.random.default_rng(seed)
    mem, x_on = [], [None, 0, 1, 2, 3, 4]
    for x in x_on:
        prep = np.zeros((shots, 5), dtype=np.uint8)
        if x is not None:
            prep[:, x] = 1
        flip = np.where(prep == 1, rng.random((shots, 5)) < p01, rng.random((shots, 5)) < p10)
        meas = prep ^ flip
        strings = []
        for row in meas:
            s = ["0"] * 5
            for j in range(5):
                s[positions[j]] = str(row[j])
            strings.append("".join(s))
        mem.append(strings)
    return mem, x_on


def test_qiskit_convention_detected():
    mem, x_on = synth_phase0([4, 3, 2, 1, 0])
    bm, rep = derive_bitmap(mem, x_on)
    assert bm.positions == (4, 3, 2, 1, 0) and rep["passed"]
    assert rep["map"]["matches_qiskit_convention"]


def test_nonstandard_map_detected_and_used():
    perm = [1, 3, 0, 4, 2]
    mem, x_on = synth_phase0(perm, p01=0.03, p10=0.01)
    bm, rep = derive_bitmap(mem, x_on)
    assert list(bm.positions) == perm
    assert not rep["map"]["matches_qiskit_convention"]
    bits = decode(mem[3], bm)                 # X na QB3 (indeks 2)
    assert bits[:, 2].mean() > 0.9 and bits[:, [0, 1, 3, 4]].mean() < 0.05


def test_strict_criterion_stops_on_bad_readout():
    mem, x_on = synth_phase0([4, 3, 2, 1, 0], p01=0.40, p10=0.02)
    _, rep = derive_bitmap(mem, x_on, criterion="strict")
    assert not rep["passed"] and any(f.startswith("QB") for f in rep["failures"])
    bm, rep = derive_bitmap(mem, x_on, criterion="identification")
    assert rep["passed"] and bm.positions == (4, 3, 2, 1, 0)


def test_missing_circuit_raises():
    mem, x_on = synth_phase0([4, 3, 2, 1, 0])
    with pytest.raises(Phase0Failure):
        derive_bitmap(mem[1:], x_on[1:])


def test_garbage_phase0_fails():
    rng = np.random.default_rng(1)
    mem = [["".join(rng.choice(["0", "1"], 5)) for _ in range(500)] for _ in range(6)]
    _, rep = derive_bitmap(mem, [None, 0, 1, 2, 3, 4], criterion="identification")
    assert not rep["passed"]


def test_word_index_and_basis_check():
    cfg = config_from_dict({"id": "T", "controls": ["QB1", "QB5"], "cnot_order": ["QB1", "QB5"]})
    bits = np.zeros((10, 5), dtype=np.uint8)
    bits[:, 0] = 1
    bits[:, 4] = 1                              # active=(0,2,4) -> k = 1 + 4 = 5
    assert set(word_index(bits, cfg.active)) == {5}
    assert basis_check(bits, cfg, 5)["ok"]
    assert not basis_check(bits, cfg, 4)["ok"]
    tie = np.vstack([bits[:5], np.zeros((5, 5), np.uint8)])
    r = basis_check(tie, cfg, 5)
    assert r["ok"] and r["tie"]


def test_counts_match_memory():
    assert counts_match_memory({"00 1": 2, "001": 1}, ["001", "001", "001"])
    assert not counts_match_memory({"001": 2}, ["001", "001", "011"])
