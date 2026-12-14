"""Wybór metryki błędu CZ z kalibracji (struktura jak w quality metric set Odry 5)."""

import pytest

from eqrng.backend import cz_error_from_metrics

ODRA_LIKE = {"cz": {
    "QB3__QB1": {"fidelity": {"metrics.rb.clifford.uz_cz.QB3__QB1.fidelity:par=d2": 0.979}},
    "QB1__QB3": {"fidelity": {"metrics.irb.cz.crf_acstarkcrf.QB1__QB3.fidelity:par=d2": 0.992}},
}}


@pytest.mark.parametrize("pair", [("QB1", "QB3"), ("QB3", "QB1")])
def test_irb_preferred_in_both_orientations(pair):
    assert cz_error_from_metrics(ODRA_LIKE, pair) == pytest.approx(0.008)


def test_fallbacks():
    only_rb = {"cz": {"QB3__QB2": {"fidelity": {"metrics.rb.clifford.uz_cz.QB3__QB2.fidelity": 0.97}}}}
    assert cz_error_from_metrics(only_rb, ("QB2", "QB3")) == pytest.approx(0.03)
    sim = {"cz": {"QB1__QB3": {"fidelity": {"metrics.irb.cz.QB1__QB3.fidelity": 0.985}}}}
    assert cz_error_from_metrics(sim, ("QB3", "QB1")) == pytest.approx(0.015)
    assert cz_error_from_metrics({}, ("QB1", "QB3")) is None
