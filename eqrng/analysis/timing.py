"""Czas pozyskania i szybkości (6.7) – z dziennika paczek i znaczników serwera."""

from __future__ import annotations

import datetime as dt

import numpy as np

# Model promotora: 96 B lokalnej losowości na epokę ML-KEM, łącze 10 Gb/s, rotacja co 1 GiB.
EPOCH_BYTES = 96
LINK_BPS = 10e9
ROTATION_BYTES = 2 ** 30
REQUIRED_BITS_PER_S = EPOCH_BYTES * 8 / (ROTATION_BYTES * 8 / LINK_BPS)   # = 894,07 bit/s
SESSION_BYTES = 128


def parse_ts(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def _sec(a, b) -> float | None:
    return (b - a).total_seconds() if a is not None and b is not None else None


def server_execution_seconds(job_data: dict | None) -> float | None:
    """Czas wykonania po stronie serwera: execution_started -> execution_ended z timeline."""
    if not job_data:
        return None
    start = end = None
    for e in job_data.get("timeline", []) or []:
        st = str(e.get("status", "")).lower()
        ts = parse_ts(e.get("timestamp"))
        if st == "execution_started" and start is None:
            start = ts
        elif st == "execution_ended":
            end = ts
    return _sec(start, end)


def _dist(vals: list[float]) -> dict:
    v = np.array([x for x in vals if x is not None], dtype=float)
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "sum": float(v.sum()), "mean": float(v.mean()), "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)), "min": float(v.min()), "max": float(v.max())}


def timing_report(batches: list[dict], eq_shots_total: int, accepted_words: int, private_bits: int,
                  pool_bytes: int, n_qubits: int) -> dict:
    bs = sorted(batches, key=lambda b: b["batch_index"])
    if not bs:
        return {"note": "brak paczek"}
    sub = [parse_ts(b["timestamps"]["t_submit"]) for b in bs]
    res = [parse_ts(b["timestamps"]["t_result"]) for b in bs]
    run = [parse_ts(b["timestamps"].get("t_first_running")) for b in bs]
    wall = _sec(sub[0], res[-1])
    per_batch = [_sec(a, b) for a, b in zip(sub, res)]
    queue = [_sec(a, b) for a, b in zip(sub, run)]
    gaps = [_sec(res[i], sub[i + 1]) for i in range(len(bs) - 1)]
    exe = [server_execution_seconds(b.get("server_job_data")) for b in bs]
    exe_known = [x for x in exe if x is not None]
    exe_total = float(sum(exe_known)) if len(exe_known) == len(bs) else None
    shots_all = sum(b["n_circuits"] * b["shots_per_circuit"] for b in bs)
    eq_fraction = eq_shots_total / shots_all if shots_all else float("nan")

    def rates(seconds: float | None) -> dict | None:
        if not seconds:
            return None
        r = {"eq_shots_per_s": eq_shots_total / seconds, "accepted_words_per_s": accepted_words / seconds,
             "private_bits_per_s": private_bits / seconds, "pool_bytes_per_s": pool_bytes / seconds}
        r["pool_bits_per_s"] = 8 * r["pool_bytes_per_s"]
        r["sessions_per_s_at_128B"] = r["pool_bytes_per_s"] / SESSION_BYTES
        r["coverage_of_894_bit_s"] = r["pool_bits_per_s"] / REQUIRED_BITS_PER_S
        return r

    out = {
        "n_batches": len(bs),
        "first_t_submit": bs[0]["timestamps"]["t_submit"], "last_t_result": bs[-1]["timestamps"]["t_result"],
        "wall_clock_s": wall,
        "server_execution_total_s": exe_total,
        "server_execution_available_batches": len(exe_known),
        "per_batch_submit_to_result_s": _dist(per_batch),
        "per_batch_queue_submit_to_running_s": _dist(queue),
        "per_batch_server_execution_s": _dist(exe_known),
        "gaps_between_batches_s": _dist(gaps),
        "shots_all_circuits": shots_all, "eq_shots": eq_shots_total, "eq_share_of_shots": eq_fraction,
        "rates_wall_clock": rates(wall),
        "rates_server_execution": rates(exe_total),
        "rates_eq_only_server_execution": rates(exe_total * eq_fraction) if exe_total else None,
        "rates_eq_only_wall_clock": rates(wall * eq_fraction) if wall else None,
        "eq_only_note": "przeliczenie 'tylko EQ': czas pomnożony przez udział strzałów EQ – kontrole (stany bazowe, H) "
                        "zajmują resztę czasu QPU",
        "requirement_bits_per_s": REQUIRED_BITS_PER_S,
        "requirement_note": "96 B na epokę ML-KEM, 10 Gb/s, rotacja co 1 GiB -> 894,07 bit/s; sesje po 128 B puli",
        "batch_times": [{"batch_index": b["batch_index"], "config_id": b["config_id"], "submit_to_result_s": p,
                         "queue_s": q, "server_execution_s": e, "t_submit": b["timestamps"]["t_submit"]}
                        for b, p, q, e in zip(bs, per_batch, queue, exe)],
        "n_qubits": n_qubits,
    }
    return out
