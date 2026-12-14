"""Losowanie ról z zobowiązaniem (commit) ziarna.

Ziarno 256-bitowe z `secrets` powstaje przed kampanią; do manifestu trafia tylko jego
SHA-256. Ziarno trzymane jest w `secrets/` (poza gitem i poza katalogiem danych) i
ujawniane (`roles_seed_reveal.json`) dopiero po zakończeniu kampanii.

Dla każdego przyjętego słowa EQ (parzysta suma) – w kolejności: numer paczki, pozycja
obwodu w zadaniu, numer strzału – losowana jest permutacja n pozycji (pozycje = kubity
active rosnąco) generatorem numpy.random.Generator(PCG64(ziarno)):
pozycja 1 -> S_pub, pozycje 2..n-1 -> S_priv_1..S_priv_{n-2}, pozycja n -> S_ctrl.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from pathlib import Path

import numpy as np

from .backend import utc_now


def generate_seed() -> bytes:
    return secrets.token_bytes(32)


def commitment(seed: bytes) -> str:
    return hashlib.sha256(seed).hexdigest()


def seed_path(secrets_dir: Path, campaign: str) -> Path:
    return secrets_dir / f"{campaign}_roles_seed.hex"


def create_seed_file(secrets_dir: Path, campaign: str, fresh: bool = False) -> str:
    """Tworzy ziarno i zwraca jego zobowiązanie SHA-256.

    fresh=True (nowa kampania): istniejący plik jest odsuwany, bo mógł zostać ujawniony w poprzednim przebiegu.
    """
    secrets_dir.mkdir(parents=True, exist_ok=True)
    p = seed_path(secrets_dir, campaign)
    if p.exists() and fresh:
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        p.rename(p.with_name(f"{p.name}.superseded_{stamp}"))
    elif p.exists():
        return commitment(bytes.fromhex(p.read_text().strip()))
    seed = generate_seed()
    p.write_text(seed.hex() + "\n")
    return commitment(seed)


def reveal_seed(secrets_dir: Path, campaign: str, campaign_dir: Path, expected_commitment: str) -> dict:
    seed = bytes.fromhex(seed_path(secrets_dir, campaign).read_text().strip())
    if commitment(seed) != expected_commitment:
        raise RuntimeError("Ziarno ról nie zgadza się ze zobowiązaniem w manifeście")
    doc = {"campaign": campaign, "roles_seed_hex": seed.hex(), "sha256": expected_commitment,
           "revealed_utc": utc_now()}
    with open(campaign_dir / "roles_seed_reveal.json", "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return doc


def load_revealed_seed(campaign_dir: Path, expected_commitment: str, secrets_dir: Path | None = None,
                       campaign: str | None = None) -> bytes:
    p = campaign_dir / "roles_seed_reveal.json"
    if p.exists():
        seed = bytes.fromhex(json.loads(p.read_text(encoding="utf-8"))["roles_seed_hex"])
    elif secrets_dir is not None and campaign is not None and seed_path(secrets_dir, campaign).exists():
        seed = bytes.fromhex(seed_path(secrets_dir, campaign).read_text().strip())
    else:
        raise FileNotFoundError("Ziarno ról nie zostało jeszcze ujawnione (kampania niezakończona?)")
    if commitment(seed) != expected_commitment:
        raise RuntimeError("Ujawnione ziarno nie zgadza się ze zobowiązaniem z manifestu")
    return seed


def role_permutations(seed: bytes, n_words: int, n: int) -> np.ndarray:
    """Macierz (n_words, n): wiersz i = permutacja pozycji dla i-tego przyjętego słowa."""
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed, "big")))
    base = np.broadcast_to(np.arange(n, dtype=np.int8), (n_words, n))
    return rng.permuted(base, axis=1)


def role_names(n: int) -> list[str]:
    return ["S_pub"] + [f"S_priv_{i}" for i in range(1, n - 1)] + ["S_ctrl"]


def assign_roles(words: np.ndarray, perms: np.ndarray) -> dict[str, np.ndarray]:
    """words: (N, n) bity przyjętych słów (kolumny = active rosnąco)."""
    n = words.shape[1]
    rows = np.arange(words.shape[0])
    return {name: words[rows, perms[:, r]].astype(np.uint8) for r, name in enumerate(role_names(n))}
