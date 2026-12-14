"""Testy statystyczne na przykładach liczbowych z NIST SP 800-22 rev. 1a (§2.x.8 / §2.x.4)."""

import numpy as np
import pytest

from eqrng.analysis import nist_tests as N
from eqrng.analysis.blocks import block_report
from eqrng.analysis.entropy import mcv
from eqrng.analysis.postprocess import sha256_condition, von_neumann, xor_fold

EPS100 = ("11001001000011111101101010100010001000010110100011"
          "00001000110100110001001100011001100010100010111000")
EPS128 = ("11001100000101010110110001001100111000000000001001"
          "00110101010001000100111101011010000000110101111100"
          "1100111001101101100010110010")


def bits(s):
    return np.array([int(c) for c in s], dtype=np.uint8)


def p(res, key):
    return res["ps"][key]


def test_frequency():
    assert p(N.t_frequency(bits(EPS100)), "Frequency") == pytest.approx(0.109599, abs=1e-6)


def test_block_frequency():
    assert p(N.t_block_frequency(bits(EPS100), M=10), "BlockFrequency") == pytest.approx(0.706438, abs=1e-6)


def test_runs():
    assert p(N.t_runs(bits(EPS100)), "Runs") == pytest.approx(0.500798, abs=1e-6)


def test_longest_run():
    assert p(N.t_longest_run(bits(EPS128)), "LongestRun") == pytest.approx(0.180609, abs=1e-4)


def test_cusum():
    r = N.t_cusum(bits(EPS100))
    assert p(r, "Cusum-F") == pytest.approx(0.219194, abs=1e-6)
    assert p(r, "Cusum-B") == pytest.approx(0.114866, abs=1e-6)


def test_serial():
    r = N.t_serial(bits("0011011101"), m=3)
    assert p(r, "Serial-p1") == pytest.approx(0.808792, abs=1e-6)
    assert p(r, "Serial-p2") == pytest.approx(0.670320, abs=1e-6)


def test_apen():
    assert p(N.t_apen(bits("0100110101"), m=3), "ApEn") == pytest.approx(0.261961, abs=1e-6)
    assert p(N.t_apen(bits(EPS100), m=2), "ApEn") == pytest.approx(0.235301, abs=1e-6)


def test_excursion_cycles_follow_standard():
    s, cyc, J = N.excursion_cycles(bits("0110110101"))       # przykład §2.14.4
    assert J == 3
    assert int(np.count_nonzero(s == 1)) == 4
    # S_n = 0: dopisane zero nie jest dodatkowym powrotem (archiwum liczyło tu J = 3)
    assert N.excursion_cycles(bits("0110"))[2] == 2


def test_random_excursions_example():
    r = N.t_random_excursions(bits("0110110101"), min_cycles=0)
    # NIST liczy przykład z zaokrągloną tablicą pi_k (0,0312 zamiast 1/32), stąd tolerancja 1e-4
    assert p(r, "RandExc(x=+1)") == pytest.approx(0.502529, abs=1e-4)


def test_random_excursions_variant_example():
    r = N.t_random_excursions_variant(bits("0110110101"), min_cycles=0)
    assert p(r, "RandExcVar(x=+1)") == pytest.approx(0.683091, abs=1e-6)


def test_out_of_range_not_counted():
    b = np.random.default_rng(0).integers(0, 2, 5000).astype(np.uint8)
    bat = N.run_battery(b)
    s = N.summarize(bat)
    statuses = {e["test"]: e["applicable"] for e in bat}
    assert not statuses["Overlapping Template"] and not statuses["Maurer's Universal"]
    assert not statuses["Random Excursions Variant"]
    assert s["tests_out_of_range"] >= 4
    assert s["passed_p_values"] + s["failed_p_values"] == sum(len(e["ps"]) for e in bat if e["applicable"])


def test_random_data_passes_and_biased_fails():
    rng = np.random.default_rng(2026)
    good = rng.integers(0, 2, 1_000_000).astype(np.uint8)
    bat = N.run_battery(good)
    s = N.summarize(bat)
    assert s["failed_p_values"] <= 2
    out = {e["test"] for e in bat if not e["applicable"]}
    assert out <= {"Random Excursions", "Random Excursions Variant"}   # J < 500 bywa przy n = 10^6
    biased = (rng.random(1_000_000) < 0.46).astype(np.uint8)
    assert p(N.t_frequency(biased), "Frequency") < 1e-10


def test_universal_detects_structure():
    rng = np.random.default_rng(5)
    good = rng.integers(0, 2, 500_000).astype(np.uint8)
    assert p(N.t_universal(good), "Universal") > 0.001
    periodic = np.tile(np.array([0, 1, 1, 0, 1, 0, 0], dtype=np.uint8), 500_000 // 7 + 1)[:500_000]
    assert p(N.t_universal(periodic), "Universal") < 1e-6


def test_block_report_counts():
    rng = np.random.default_rng(3)
    streams = {"S_pub": rng.integers(0, 2, 1_200_000).astype(np.uint8),
               "S_priv_1": (rng.random(1_200_000) < 0.46).astype(np.uint8)}
    rep = block_report(streams)
    assert rep["streams"]["S_pub"]["n_blocks"] == 100
    assert rep["streams"]["S_pub"]["rejected"] <= 5
    assert rep["streams"]["S_priv_1"]["rejected"] == 100
    j = rep["private_rejected_when_public_passed"]["S_priv_1"]
    assert j["private_rejected_given_public_passed"] == j["public_passed"]


def test_postprocessing():
    assert von_neumann(bits("0110001111")).tolist() == [0, 1]
    assert xor_fold(bits("011011")).tolist() == [1, 1, 0]
    assert len(sha256_condition(np.zeros(1100, np.uint8))) == 512


def test_mcv():
    r = mcv(np.array([1] * 600 + [0] * 400, dtype=np.uint8))
    assert r["p_hat"] == 0.6 and r["p_upper_99"] > 0.6 and r["H_min_per_bit_lower"] < -np.log2(0.6)
