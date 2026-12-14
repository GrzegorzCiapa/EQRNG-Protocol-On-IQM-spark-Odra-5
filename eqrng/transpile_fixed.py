"""Transpilacja ze stałym układem fizycznym + asercje.

Bez automatycznego wyboru układu i bez routingu: `initial_layout` = tożsamość,
`layout_method="trivial"`, `routing_method="none"`. Każde naruszenie (SWAP, zła liczba
CZ, CZ poza parą (QB3, peryferyjny), zmieniony układ, pomiar nie do swojego bitu)
przerywa przygotowanie kampanii.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

from qiskit import QuantumCircuit, qasm3, qpy, transpile

from .layouts import CZ_PAIRS, IDENTITY_LAYOUT, PARITY_INDEX, qb_name


class TranspileAssertionError(AssertionError):
    pass


@dataclass
class CircuitSpec:
    key: str                  # unikalny klucz, np. "A01/EQ/3"
    circuit: QuantumCircuit
    active: tuple[int, ...]   # kubity fizyczne, które muszą być zmierzone
    expected_cz: int


def _qidx(qc: QuantumCircuit, q) -> int:
    return qc.find_bit(q).index


def check_transpiled(tqc: QuantumCircuit, spec: CircuitSpec) -> dict:
    ops = dict(tqc.count_ops())
    if any(name in ops for name in ("swap", "iswap", "ecr", "cx")):
        raise TranspileAssertionError(f"{spec.key}: niedozwolone bramki dwukubitowe {ops}")
    cz_pairs = []
    measured: dict[int, int] = {}
    touched: set[int] = set()
    for inst in tqc.data:
        name = inst.operation.name
        qs = [_qidx(tqc, q) for q in inst.qubits]
        if name in ("barrier",):
            continue
        touched.update(qs)
        if len(qs) == 2:
            if name != "cz":
                raise TranspileAssertionError(f"{spec.key}: bramka dwukubitowa {name} na {qs}")
            if frozenset(qs) not in CZ_PAIRS:
                raise TranspileAssertionError(f"{spec.key}: CZ na parze {qs} spoza (QB3, peryferyjny)")
            other = qs[0] if qs[1] == PARITY_INDEX else qs[1]
            if other not in spec.active:
                raise TranspileAssertionError(f"{spec.key}: CZ z nieużywanym kubitem {qb_name(other)}")
            cz_pairs.append(sorted(qs))
        elif len(qs) > 2:
            raise TranspileAssertionError(f"{spec.key}: bramka {name} na {len(qs)} kubitach")
        if name == "measure":
            c = tqc.find_bit(inst.clbits[0]).index
            if c != qs[0]:
                raise TranspileAssertionError(f"{spec.key}: kubit {qs[0]} mierzony do bitu {c}")
            if qs[0] in measured:
                raise TranspileAssertionError(f"{spec.key}: kubit {qs[0]} mierzony dwukrotnie")
            measured[qs[0]] = c
    if len(cz_pairs) != spec.expected_cz:
        raise TranspileAssertionError(f"{spec.key}: {len(cz_pairs)} bramek CZ, oczekiwano {spec.expected_cz}")
    if sorted(measured) != sorted(spec.active):
        raise TranspileAssertionError(f"{spec.key}: mierzone {sorted(measured)} != używane {sorted(spec.active)}")
    if not touched.issubset(set(spec.active)):
        raise TranspileAssertionError(f"{spec.key}: operacje na nieużywanych kubitach {sorted(touched - set(spec.active))}")
    layout = tqc.layout
    init = layout.initial_index_layout() if layout is not None else IDENTITY_LAYOUT
    final = layout.final_index_layout() if layout is not None else IDENTITY_LAYOUT
    if list(init) != IDENTITY_LAYOUT or list(final) != IDENTITY_LAYOUT:
        raise TranspileAssertionError(f"{spec.key}: układ zmieniony (initial={init}, final={final})")
    return {
        "key": spec.key,
        "name": tqc.name,
        "initial_layout": list(init),
        "final_layout": list(final),
        "active_physical": [qb_name(q) for q in spec.active],
        "cz_pairs": [[qb_name(a), qb_name(b)] for a, b in cz_pairs],
        "count_ops": {k: int(v) for k, v in ops.items()},
        "depth": int(tqc.depth()),
        "qasm3": qasm3.dumps(tqc),
    }


def transpile_fixed(specs: list[CircuitSpec], target_backend, optimization_level: int = 1,
                    seed_transpiler: int = 0) -> tuple[list[QuantumCircuit], list[dict]]:
    circuits, records = [], []
    for spec in specs:
        if spec.circuit.num_qubits != len(IDENTITY_LAYOUT):
            raise TranspileAssertionError(f"{spec.key}: obwód musi mieć 5 kubitów")
        tqc = transpile(
            spec.circuit,
            backend=target_backend,
            initial_layout=IDENTITY_LAYOUT,
            layout_method="trivial",
            routing_method="none",
            optimization_level=optimization_level,
            seed_transpiler=seed_transpiler,
        )
        tqc.name = spec.circuit.name
        tqc.metadata = dict(spec.circuit.metadata or {})
        records.append(check_transpiled(tqc, spec))
        circuits.append(tqc)
    return circuits, records


def save_transpiled(circuits: list[QuantumCircuit], records: list[dict], directory: Path, meta: dict) -> dict:
    """Zapis obwodów po transpilacji (QPY – do wykonania, JSON z QASM3 – do dokumentacji)."""
    directory.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    qpy.dump(circuits, buf)
    data = buf.getvalue()
    (directory / "circuits.qpy").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    with open(directory / "transpiled_circuits.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "qpy_sha256": digest, "circuits": records}, f, ensure_ascii=False, indent=1)
    return {"qpy_file": "circuits.qpy", "qpy_sha256": digest, "n_circuits": len(circuits)}


def load_transpiled(directory: Path, expected_sha256: str | None = None) -> tuple[list[QuantumCircuit], list[dict]]:
    data = (directory / "circuits.qpy").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise RuntimeError(f"Plik circuits.qpy zmieniony (sha256 {digest} != {expected_sha256})")
    circuits = qpy.load(io.BytesIO(data))
    with open(directory / "transpiled_circuits.json", encoding="utf-8") as f:
        records = json.load(f)["circuits"]
    if len(records) != len(circuits):
        raise RuntimeError("Niezgodna liczba obwodów w QPY i JSON")
    return circuits, records
