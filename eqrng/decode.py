"""Dekoder bitów wyznaczany empirycznie w Fazie 0 + rozbiór wyników zadania na obwody."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .layouts import N_PHYSICAL, Configuration, qb_name

QISKIT_POSITIONS = tuple(N_PHYSICAL - 1 - j for j in range(N_PHYSICAL))


class Phase0Failure(RuntimeError):
    pass


@dataclass(frozen=True)
class BitMap:
    """positions[j] = pozycja bitu kubitu fizycznego j w napisie `memory`."""

    positions: tuple[int, ...]
    length: int = N_PHYSICAL

    def to_dict(self) -> dict:
        return {"positions": list(self.positions), "length": self.length,
                "by_qubit": {qb_name(j): p for j, p in enumerate(self.positions)},
                "matches_qiskit_convention": tuple(self.positions) == QISKIT_POSITIONS}

    @classmethod
    def from_dict(cls, d: dict) -> "BitMap":
        return cls(tuple(int(x) for x in d["positions"]), int(d.get("length", N_PHYSICAL)))


def memory_to_chars(memory: list[str], length: int = N_PHYSICAL) -> np.ndarray:
    """Lista napisów -> macierz (strzały, length) uint8 w kolejności pozycji napisu."""
    clean = [s.replace(" ", "") for s in memory]
    if not clean:
        return np.zeros((0, length), dtype=np.uint8)
    bad = {len(s) for s in clean if len(s) != length}
    if bad:
        raise ValueError(f"Napisy memory o długości {bad}, oczekiwano {length}")
    raw = np.frombuffer("".join(clean).encode("ascii"), dtype=np.uint8).reshape(len(clean), length)
    if not np.all((raw == 48) | (raw == 49)):
        raise ValueError("memory zawiera znaki inne niż 0/1")
    return (raw - 48).astype(np.uint8)


def derive_bitmap(phase0_memory: list[list[str]], x_on: list[int | None], min_fraction: float = 0.90,
                  criterion: str = "strict", min_lift: float = 0.30, max_crosstalk: float = 0.10) -> tuple[BitMap, dict]:
    """Mapa 'kubit fizyczny -> pozycja' z obwodu pustego i obwodów X_j.

    Kryterium 'strict': dla każdego j >= min_fraction strzałów ma jedynkę dokładnie na jednej,
    oczekiwanej pozycji. Kryterium 'identification': pozycja z największym przyrostem udziału
    jedynek względem obwodu pustego, przyrost >= min_lift, pozostałe |zmiany| <= max_crosstalk.
    Raport zawiera obie miary niezależnie od wybranego kryterium.
    """
    if criterion not in ("strict", "identification"):
        raise ValueError(criterion)
    mats = {x: memory_to_chars(m) for m, x in zip(phase0_memory, x_on)}
    if None not in mats:
        raise Phase0Failure("Brak obwodu pustego w Fazie 0")
    base = mats[None].mean(axis=0)
    report: dict = {"criterion": criterion, "min_fraction": min_fraction, "min_lift": min_lift,
                    "max_crosstalk": max_crosstalk, "empty_ones_fraction_by_position": base.tolist(),
                    "empty_all_zero_fraction": float(np.mean(mats[None].sum(axis=1) == 0)), "qubits": {}}
    positions: list[int] = []
    failures: list[str] = []
    for j in range(N_PHYSICAL):
        if j not in mats:
            raise Phase0Failure(f"Brak obwodu X na {qb_name(j)}")
        m = mats[j]
        frac = m.mean(axis=0)
        lift = frac - base
        pos = int(np.argmax(lift))
        single = m.sum(axis=1) == 1
        exact = float(np.mean(single & (m[:, pos] == 1)))
        others = np.delete(lift, pos)
        crosstalk = float(np.max(np.abs(others))) if len(others) else 0.0
        strict_ok = exact >= min_fraction
        ident_ok = lift[pos] >= min_lift and crosstalk <= max_crosstalk
        report["qubits"][qb_name(j)] = {
            "position": pos,
            "ones_fraction_by_position": frac.tolist(),
            "lift_vs_empty": lift.tolist(),
            "fraction_exactly_one_at_position": exact,
            "max_crosstalk_other_positions": crosstalk,
            "strict_ok": bool(strict_ok),
            "identification_ok": bool(ident_ok),
            "qiskit_expected_position": QISKIT_POSITIONS[j],
        }
        ok = strict_ok if criterion == "strict" else ident_ok
        if not ok:
            failures.append(f"{qb_name(j)}: dokładnie jedna jedynka na pozycji {pos} w {exact:.3f} strzałów, "
                            f"przyrost {lift[pos]:.3f}, przesłuch {crosstalk:.3f}")
        positions.append(pos)
    if len(set(positions)) != N_PHYSICAL:
        failures.append(f"Mapa nie jest bijekcją: {positions}")
    bm = BitMap(tuple(positions))
    report["map"] = bm.to_dict()
    report["passed"] = not failures
    report["failures"] = failures
    report["qiskit_convention_assertion"] = (
        "zgodna z konwencją Qiskit (bit klasyczny j na pozycji 4-j)" if bm.to_dict()["matches_qiskit_convention"]
        else "NIEZGODNA z konwencją Qiskit – dekoder używa mapy empirycznej"
    )
    return bm, report


def decode(memory: list[str], bm: BitMap) -> np.ndarray:
    """Napisy memory -> macierz (strzały, 5) uint8; kolumna j = kubit fizyczny j."""
    chars = memory_to_chars(memory, bm.length)
    return chars[:, list(bm.positions)]


def word_index(bits: np.ndarray, active: tuple[int, ...]) -> np.ndarray:
    """Indeks słowa k = sum_i bit(active[i]) << i."""
    k = np.zeros(bits.shape[0], dtype=np.int64)
    for i, q in enumerate(active):
        k |= bits[:, q].astype(np.int64) << i
    return k


def check_unmeasured_zero(bits: np.ndarray, active: tuple[int, ...]) -> bool:
    inactive = [q for q in range(N_PHYSICAL) if q not in active]
    return not inactive or not bits[:, inactive].any()


def counts_match_memory(counts: dict[str, int], memory: list[str]) -> bool:
    c1 = Counter(s.replace(" ", "") for s in memory)
    c2: Counter = Counter()
    for k, v in counts.items():
        c2[k.replace(" ", "")] += int(v)
    return c1 == c2


def basis_check(bits: np.ndarray, cfg: Configuration, k: int) -> dict:
    words = word_index(bits, cfg.active)
    hist = np.bincount(words, minlength=2 ** cfg.n)
    maxima = np.flatnonzero(hist == hist.max())
    tie = len(maxima) > 1
    ok = bool(k in maxima)
    top = k if ok else int(maxima[0])
    return {"k": k, "most_frequent": top, "ok": ok, "tie": tie, "tied_with": maxima.tolist() if tie else [],
            "fraction_correct": float(hist[k] / max(len(words), 1))}
