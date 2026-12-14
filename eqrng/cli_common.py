"""Wspólne elementy skryptów uruchomieniowych."""

from __future__ import annotations

import sys
from pathlib import Path

from .backend import PROJECT_ROOT, utc_now
from .layouts import load_yaml

SIM_PRESETS = {
    # Sekcja 7.2: P(0|1)=0,40 na QB5, 0,05 na pozostałych; P(1|0)=0,02; depolaryzacja CZ.
    "injected": {"p01": {0: 0.05, 1: 0.05, 2: 0.05, 3: 0.05, 4: 0.40},
                 "p10": {0: 0.02, 1: 0.02, 2: 0.02, 3: 0.02, 4: 0.02},
                 "cz_depolarizing": 0.02},
    "ideal": {},
}


def backend_config(path: str | Path | None = None) -> dict:
    return load_yaml(path or PROJECT_ROOT / "config" / "backend.yaml")


def phase0_config(path: str | Path | None = None) -> dict:
    return load_yaml(path or PROJECT_ROOT / "config" / "phase0_bitorder.yaml")


class TeeLog:
    """Wypisuje na konsolę i dopisuje do pliku tekstowego (bez sekretów)."""

    def __init__(self, path: Path | None = None):
        self.path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = f"[{utc_now()}] {msg}"
        print(line, flush=True)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def require_qpu_confirmation(args) -> None:
    if args.backend == "iqm" and not args.confirm_qpu:
        sys.exit("Uruchomienie na QPU wymaga jawnej flagi --confirm-qpu (zgoda na pomiar).")
