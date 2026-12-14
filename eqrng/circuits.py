"""Obwody: EQRNG, stany bazowe, kontrola H, test X (Faza 0).

Każdy obwód ma 5 kubitów i 5 bitów klasycznych; kubit fizyczny j -> bit klasyczny j
(`measure(q_j, c_j)`), mierzone są tylko kubity używane w danej konfiguracji.
"""

from __future__ import annotations

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from .layouts import N_PHYSICAL, Configuration, qb_name


def _blank(name: str) -> QuantumCircuit:
    return QuantumCircuit(QuantumRegister(N_PHYSICAL, "q"), ClassicalRegister(N_PHYSICAL, "c"), name=name)


def _measure(qc: QuantumCircuit, qubits) -> None:
    for q in qubits:
        qc.measure(q, q)


def eqrng_circuit(cfg: Configuration, copy: int = 0) -> QuantumCircuit:
    """H na kubitach sterujących, CX(c_i, p) w kolejności z konfiguracji, pomiar n kubitów."""
    qc = _blank(f"{cfg.id}_EQ{copy:02d}")
    for c in cfg.controls:
        qc.h(c)
    for c in cfg.cnot_order:
        qc.cx(c, cfg.parity)
    _measure(qc, cfg.active)
    qc.metadata = {"kind": "EQ", "config": cfg.id, "index": copy}
    return qc


def basis_circuit(cfg: Configuration, k: int) -> QuantumCircuit:
    """Stan bazowy k: X na active[i] dla bitu i liczby k równego 1."""
    if not 0 <= k < 2 ** cfg.n:
        raise ValueError(f"k={k} poza zakresem dla n={cfg.n}")
    qc = _blank(f"{cfg.id}_B{k:0{cfg.n}b}")
    for i, q in enumerate(cfg.active):
        if (k >> i) & 1:
            qc.x(q)
    _measure(qc, cfg.active)
    qc.metadata = {"kind": "B", "config": cfg.id, "index": k,
                   "prepared": {qb_name(q): (k >> i) & 1 for i, q in enumerate(cfg.active)}}
    return qc


def h_control_circuit(cfg: Configuration) -> QuantumCircuit:
    """H na każdym z n używanych kubitów, bez CNOT."""
    qc = _blank(f"{cfg.id}_H")
    for q in cfg.active:
        qc.h(q)
    _measure(qc, cfg.active)
    qc.metadata = {"kind": "H", "config": cfg.id, "index": 0}
    return qc


def circuit_for(cfg: Configuration, kind: str, index: int) -> QuantumCircuit:
    if kind == "EQ":
        return eqrng_circuit(cfg, index)
    if kind == "B":
        return basis_circuit(cfg, index)
    if kind == "H":
        return h_control_circuit(cfg)
    raise ValueError(kind)


def phase0_circuits() -> list[QuantumCircuit]:
    """Obwód pusty + X na kubicie j (j = 0..4); pomiar wszystkich 5 kubitów."""
    out = []
    empty = _blank("P0_empty")
    _measure(empty, range(N_PHYSICAL))
    empty.metadata = {"kind": "P0", "x_on": None}
    out.append(empty)
    for j in range(N_PHYSICAL):
        qc = _blank(f"P0_X_{qb_name(j)}")
        qc.x(j)
        _measure(qc, range(N_PHYSICAL))
        qc.metadata = {"kind": "P0", "x_on": j}
        out.append(qc)
    return out


def expected_cz(kind: str, n: int) -> int:
    return n - 1 if kind == "EQ" else 0
