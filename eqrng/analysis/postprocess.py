"""Przetwarzanie końcowe – trzy osobne potoki + eksport puli (klucz kondycjonowany, jawne dane testowe)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def von_neumann(bits: np.ndarray) -> np.ndarray:
    n = len(bits) // 2 * 2
    a, b = bits[:n:2], bits[1:n:2]
    keep = a != b
    return a[keep].astype(np.uint8)          # 10 -> 1, 01 -> 0


def xor_fold(bits: np.ndarray) -> np.ndarray:
    n = len(bits) // 2 * 2
    return (bits[0:n:2] ^ bits[1:n:2]).astype(np.uint8)


def sha256_condition_bytes(bits: np.ndarray) -> bytes:
    """Bloki 512 bitów -> SHA-256 (256 bitów); niepełny ostatni blok odrzucany."""
    nblocks = len(bits) // 512
    if nblocks == 0:
        return b""
    data = np.packbits(np.asarray(bits[: nblocks * 512], dtype=np.uint8)).reshape(nblocks, 64)
    return b"".join(hashlib.sha256(row.tobytes()).digest() for row in data)


def sha256_condition(bits: np.ndarray) -> np.ndarray:
    out = sha256_condition_bytes(bits)
    return np.unpackbits(np.frombuffer(out, dtype=np.uint8)) if out else np.zeros(0, np.uint8)


PIPELINES = {"XOR-folding 2:1": xor_fold, "von Neumann": von_neumann, "SHA-256 (512->256)": sha256_condition}


def export_pool(private_streams: dict[str, np.ndarray], n_qubits: int, out_dir: Path) -> dict:
    """pool_<n>q.bin = konkatenacja SHA-256 z bloków 512-bitowych każdego strumienia prywatnego."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parts, manifest_streams = [], []
    for name in sorted(private_streams):
        b = sha256_condition_bytes(private_streams[name])
        parts.append(b)
        manifest_streams.append({"stream": name, "input_bits": int(len(private_streams[name])),
                                 "blocks_512": int(len(private_streams[name]) // 512), "output_bytes": len(b)})
    pool = b"".join(parts)
    path = out_dir / f"pool_{n_qubits}q.bin"
    path.write_bytes(pool)
    man = {
        "file": path.name, "bytes": len(pool), "sha256_of_file": hashlib.sha256(pool).hexdigest(),
        "streams": manifest_streams, "order": "strumienie alfabetycznie, w każdym bloki w kolejności pozyskania",
        "description": "klucz kondycjonowany (jawne dane testowe): SHA-256 z bloków 512 bitów strumieni "
                       "prywatnych z losowymi rolami. Testy statystyczne nie potwierdzają entropii; "
                       "operator QPU zna surowe wyniki.",
    }
    with open(out_dir / f"pool_{n_qubits}q_manifest.json", "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    return man
