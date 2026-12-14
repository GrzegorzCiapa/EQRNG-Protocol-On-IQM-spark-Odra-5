import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def fake_backend():
    from iqm.qiskit_iqm import IQMFakeAdonis

    return IQMFakeAdonis()


@pytest.fixture()
def fast_bcfg():
    """Ustawienia wykonawcy bez czekania (testy na symulatorze)."""
    return {"poll_interval_s": 0, "retry_delay_s": 0, "max_status_retries": 3, "max_submit_retries": 3,
            "follow_default_calibration": True, "transpile": {"optimization_level": 1, "seed_transpiler": 1}}


@pytest.fixture()
def phase0_cfg():
    return {"shots_per_circuit": 400, "min_fraction": 0.9, "min_lift": 0.3, "max_crosstalk": 0.1}
