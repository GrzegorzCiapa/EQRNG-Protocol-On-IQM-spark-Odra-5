"""Konfiguracje fizyczne: przypisanie kubitów, kolejność CNOT, plan kampanii.

Odra 5 (IQM Spark): gwiazda, centralny QB3; w Qiskit QB1..QB5 = indeksy 0..4.
Wszystkie obwody budowane są na 5 kubitach fizycznych z układem tożsamościowym
(indeks w obwodzie = indeks fizyczny), a kubit fizyczny j mierzony jest zawsze do
bitu klasycznego j. Dzięki temu mapa z Fazy 0 dekoduje każdy obwód kampanii.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

N_PHYSICAL = 5
QUBIT_NAMES = ("QB1", "QB2", "QB3", "QB4", "QB5")
PARITY_INDEX = 2
PERIPHERAL_INDICES = (0, 1, 3, 4)
CZ_PAIRS = frozenset(frozenset((PARITY_INDEX, p)) for p in PERIPHERAL_INDICES)
IDENTITY_LAYOUT = list(range(N_PHYSICAL))


def qb_index(name: str) -> int:
    if name not in QUBIT_NAMES:
        raise ValueError(f"Nieznany kubit fizyczny: {name!r}")
    return QUBIT_NAMES.index(name)


def qb_name(index: int) -> str:
    return QUBIT_NAMES[index]


@dataclass(frozen=True)
class Configuration:
    """Jedna konfiguracja EQRNG: kubit parzystości, kubity sterujące, kolejność CNOT."""

    id: str
    parity: int
    controls: tuple[int, ...]
    cnot_order: tuple[int, ...]

    @property
    def n(self) -> int:
        return len(self.controls) + 1

    @property
    def active(self) -> tuple[int, ...]:
        """Używane kubity fizyczne rosnąco; bit i indeksu stanu bazowego k <-> active[i]."""
        return tuple(sorted((*self.controls, self.parity)))

    def cnot_position(self, q: int) -> int | None:
        """Pozycja (od 1) kubitu sterującego w kolejności CNOT; None dla parzystości."""
        return self.cnot_order.index(q) + 1 if q in self.cnot_order else None

    def circuit_role(self, q: int) -> str:
        return "parzystosc" if q == self.parity else "sterujacy"

    def describe(self) -> dict:
        return {
            "id": self.id,
            "n_qubits": self.n,
            "parity_qubit": qb_name(self.parity),
            "control_qubits": [qb_name(q) for q in self.controls],
            "cnot_order": [qb_name(q) for q in self.cnot_order],
            "active_physical": [qb_name(q) for q in self.active],
            "logical_to_physical": {
                **{f"c{i + 1}": qb_name(q) for i, q in enumerate(self.controls)},
                "p": qb_name(self.parity),
            },
            "physical_indices": {qb_name(q): q for q in self.active},
            "basis_index_bit_order": "bit i indeksu k <-> active_physical[i]",
        }

    def validate(self) -> None:
        if self.parity != PARITY_INDEX:
            raise ValueError(f"{self.id}: parzystość musi być na QB3 (jedyny kubit sprzężony ze wszystkimi)")
        if len(set(self.controls)) != len(self.controls):
            raise ValueError(f"{self.id}: powtórzony kubit sterujący")
        for q in self.controls:
            if q not in PERIPHERAL_INDICES:
                raise ValueError(f"{self.id}: kubit sterujący {qb_name(q)} nie jest peryferyjny")
        if sorted(self.cnot_order) != sorted(self.controls):
            raise ValueError(f"{self.id}: kolejność CNOT nie jest permutacją kubitów sterujących")


def config_from_dict(d: dict, parity_name: str = "QB3") -> Configuration:
    cfg = Configuration(
        id=str(d["id"]),
        parity=qb_index(d.get("parity", parity_name)),
        controls=tuple(qb_index(x) for x in d["controls"]),
        cnot_order=tuple(qb_index(x) for x in d["cnot_order"]),
    )
    cfg.validate()
    return cfg


@dataclass
class CampaignConfig:
    campaign: str
    n_qubits: int
    shots_per_circuit: int
    rounds: int
    round_order_seed: int
    max_circuits_per_job: int | None
    configurations: list[Configuration]
    quick: bool = False
    source_path: str | None = None
    raw: dict = field(default_factory=dict)

    def config_by_id(self, cid: str) -> Configuration:
        for c in self.configurations:
            if c.id == cid:
                return c
        raise KeyError(cid)

    def to_dict(self) -> dict:
        return {
            "campaign": self.campaign,
            "n_qubits": self.n_qubits,
            "shots_per_circuit": self.shots_per_circuit,
            "rounds": self.rounds,
            "round_order_seed": self.round_order_seed,
            "max_circuits_per_job": self.max_circuits_per_job,
            "quick": self.quick,
            "source_path": self.source_path,
            "configurations": [c.describe() for c in self.configurations],
            "raw_yaml": self.raw,
        }

    def fingerprint(self) -> str:
        """Skrót SHA-256 parametrów wpływających na plan i obwody (kontrola przy wznowieniu)."""
        core = {k: v for k, v in self.to_dict().items() if k not in ("source_path", "raw_yaml")}
        return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_campaign(path: str | Path, quick: bool = False, overrides: dict | None = None) -> CampaignConfig:
    raw = load_yaml(path)
    parity_name = raw.get("parity_qubit", "QB3")
    cfgs = [config_from_dict(d, parity_name) for d in raw["configurations"]]
    ids = [c.id for c in cfgs]
    if len(set(ids)) != len(ids):
        raise ValueError("Powtórzone identyfikatory konfiguracji")
    n = int(raw["n_qubits"])
    for c in cfgs:
        if c.n != n:
            raise ValueError(f"{c.id}: {c.n} kubitów, a kampania deklaruje {n}")
    shots = int(raw["shots_per_circuit"])
    rounds = int(raw["rounds"])
    campaign = str(raw["campaign"])
    if quick:
        q = raw.get("quick", {})
        shots = int(q.get("shots_per_circuit", 200))
        rounds = int(q.get("rounds", 1))
        campaign = campaign + "_quick"
    overrides = overrides or {}
    shots = int(overrides.get("shots_per_circuit", shots))
    rounds = int(overrides.get("rounds", rounds))
    return CampaignConfig(
        campaign=campaign,
        n_qubits=n,
        shots_per_circuit=shots,
        rounds=rounds,
        round_order_seed=int(raw["round_order_seed"]),
        max_circuits_per_job=raw.get("max_circuits_per_job"),
        configurations=cfgs,
        quick=quick,
        source_path=str(path),
        raw=raw,
    )


# Wzór jednego zadania i plan kampanii ---------------------------------------

def job_pattern(cfg: Configuration) -> list[tuple[str, int]]:
    """[EQ, B_0, EQ, B_1, ..., EQ, B_{2^n-1}, EQ, H] jako lista (rodzaj, indeks)."""
    pattern: list[tuple[str, int]] = []
    eq = 0
    for k in range(2 ** cfg.n):
        pattern.append(("EQ", eq))
        eq += 1
        pattern.append(("B", k))
    pattern.append(("EQ", eq))
    pattern.append(("H", 0))
    return pattern


def split_pattern(pattern: list[tuple[str, int]], max_circuits: int | None) -> list[list[tuple[str, int]]]:
    """Podział wzoru na kolejne zadania z zachowaniem przeplotu (każda część zaczyna się od EQ)."""
    if not max_circuits or len(pattern) <= max_circuits:
        return [list(pattern)]
    if max_circuits < 2:
        raise ValueError("max_circuits_per_job musi wynosić co najmniej 2 (EQ + kontrola)")
    size = max_circuits - (max_circuits % 2)
    parts = [pattern[i:i + size] for i in range(0, len(pattern), size)]
    for p in parts:
        if p[0][0] != "EQ":
            raise AssertionError("Część zadania nie zaczyna się od EQ – przeplot zaburzony")
    return parts


@dataclass(frozen=True)
class PlannedBatch:
    batch_index: int
    round: int
    position_in_round: int
    config_id: str
    part: int
    n_parts: int
    circuits: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict:
        return {
            "batch_index": self.batch_index,
            "round": self.round,
            "position_in_round": self.position_in_round,
            "config_id": self.config_id,
            "part": self.part,
            "n_parts": self.n_parts,
            "circuits": [list(c) for c in self.circuits],
        }


def round_orders(cc: CampaignConfig) -> list[list[str]]:
    """Kolejność konfiguracji w każdej rundzie (round-robin, losowana ziarnem z konfiguracji)."""
    rng = np.random.Generator(np.random.PCG64(cc.round_order_seed))
    ids = [c.id for c in cc.configurations]
    return [[ids[i] for i in rng.permutation(len(ids))] for _ in range(cc.rounds)]


def build_plan(cc: CampaignConfig) -> list[PlannedBatch]:
    plan: list[PlannedBatch] = []
    idx = 1
    for r, order in enumerate(round_orders(cc), start=1):
        for pos, cid in enumerate(order, start=1):
            parts = split_pattern(job_pattern(cc.config_by_id(cid)), cc.max_circuits_per_job)
            for pi, part in enumerate(parts, start=1):
                plan.append(PlannedBatch(idx, r, pos, cid, pi, len(parts), tuple(part)))
                idx += 1
    return plan
