"""Wczytanie danych kampanii z plików paczek + kontrole poprawności (6.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..backend import cz_error_from_metrics
from ..decode import BitMap, counts_match_memory, decode, word_index
from ..layouts import Configuration, config_from_dict, qb_name
from ..runner import read_json, read_log


@dataclass
class CampaignData:
    dir: Path
    manifest: dict
    n: int
    configs: dict[str, Configuration]
    bitmap: BitMap
    log_rows: list[dict]
    batches: list[dict] = field(default_factory=list)           # metadane paczek (bez pamięci)
    eq_bits: dict[str, np.ndarray] = field(default_factory=dict)  # (strzały, 5) – wszystkie EQ konfiguracji
    eq_global_bits: np.ndarray | None = None                    # (strzały, 5) w kolejności globalnej
    eq_global_cfg: np.ndarray | None = None                     # indeks w config_order dla każdego strzału
    basis_counts: dict[str, np.ndarray] = field(default_factory=dict)   # [przygotowany k, zmierzony m]
    basis_by_batch: dict[int, np.ndarray] = field(default_factory=dict)
    h_bits: dict[str, np.ndarray] = field(default_factory=dict)
    checks: dict = field(default_factory=dict)

    @property
    def config_order(self) -> list[str]:
        return list(self.configs)

    @property
    def campaign(self) -> str:
        return self.manifest["campaign"]


def _cfg_from_describe(d: dict) -> Configuration:
    return config_from_dict({"id": d["id"], "controls": d["control_qubits"], "cnot_order": d["cnot_order"]},
                            d["parity_qubit"])


def load_campaign_data(campaign_dir: Path, require_complete: bool = True) -> CampaignData:
    manifest = read_json(campaign_dir / "campaign_manifest.json")
    n = int(manifest["config"]["n_qubits"])
    configs = {d["id"]: _cfg_from_describe(d) for d in manifest["config"]["configurations"]}
    bm = BitMap.from_dict(manifest["decoder"])
    rows = read_log(campaign_dir / "acquisition_log.csv")
    ok_rows = {int(r["batch_index"]): r for r in rows if r["status"] == "ok"}
    data = CampaignData(dir=campaign_dir, manifest=manifest, n=n, configs=configs, bitmap=bm, log_rows=rows)

    planned = int(manifest["planned_batches"])
    cfg_codes = {cid: i for i, cid in enumerate(data.config_order)}
    eq_parts: dict[str, list[np.ndarray]] = {c: [] for c in configs}
    h_parts: dict[str, list[np.ndarray]] = {c: [] for c in configs}
    g_bits, g_cfg = [], []
    basis = {c: np.zeros((2 ** n, 2 ** n), dtype=np.int64) for c in configs}
    issues: list[str] = []
    n_counts_mismatch = n_decoder_fail = 0

    for bi in sorted(ok_rows):
        doc = read_json(campaign_dir / ok_rows[bi]["file"])
        if doc["decoder"]["positions"] != list(bm.positions):
            issues.append(f"paczka {bi}: inny dekoder niż w manifeście")
        cfg = configs[doc["config_id"]]
        bmat = np.zeros((2 ** n, 2 ** n), dtype=np.int64)
        eq_ones, eq_n = np.zeros(5, dtype=np.int64), 0
        for c in sorted(doc["circuits"], key=lambda e: e["position"]):
            if not counts_match_memory(c["counts"], c["memory"]):
                n_counts_mismatch += 1
                issues.append(f"paczka {bi}, {c['key']}: zliczenia != pamięć strzałów")
            bits = decode(c["memory"], bm)
            if c["kind"] == "EQ":
                eq_parts[cfg.id].append(bits)
                act = list(cfg.active)
                eq_ones[act] += np.rint(bits[:, act].sum(axis=0)).astype(np.int64)
                eq_n += len(bits)
                g_bits.append(bits)
                g_cfg.append(np.full(len(bits), cfg_codes[cfg.id], dtype=np.int16))
            elif c["kind"] == "B":
                k = int(c["index"])
                hist = np.bincount(word_index(bits, cfg.active), minlength=2 ** n)
                bmat[k] += hist
                if hist[k] < hist.max():
                    n_decoder_fail += 1
                    issues.append(f"paczka {bi}: B_{k} najczęstszy wynik {int(np.argmax(hist))}")
            elif c["kind"] == "H":
                h_parts[cfg.id].append(bits)
        basis[cfg.id] += bmat
        data.basis_by_batch[bi] = bmat
        cal_b = doc.get("calibration_before") or {}
        ext = cal_b.get("metrics_extracted") or {}
        cz_err = {f"{qb_name(c)}-{qb_name(cfg.parity)}": cz_error_from_metrics(ext, (qb_name(c), qb_name(cfg.parity)))
                  for c in cfg.controls}
        data.batches.append({
            "batch_index": bi, "round": doc["round"], "config_id": cfg.id, "job_id": doc["job_id"],
            "timestamps": doc["timestamps"], "status_history": doc.get("status_history", []),
            "server_job_data": doc.get("server_job_data"), "n_circuits": doc["n_circuits"],
            "shots_per_circuit": doc["shots_per_circuit"],
            "n_eq_circuits": sum(1 for c in doc["circuits"] if c["kind"] == "EQ"),
            "calibration_set_id_before": doc.get("calibration_set_id_before"),
            "calibration_set_id_after": doc.get("calibration_set_id_after"),
            "calibration_set_id_used": doc.get("calibration_set_id_used"),
            "calibration_changed": bool(doc.get("calibration_changed")),
            "cz_error": cz_err, "n_retries": doc.get("n_retries", 0),
            "eq_shots": eq_n, "eq_ones": {qb_name(q): int(eq_ones[q]) for q in cfg.active},
        })

    data.eq_bits = {c: (np.concatenate(v) if v else np.zeros((0, 5), np.uint8)) for c, v in eq_parts.items()}
    data.h_bits = {c: (np.concatenate(v) if v else np.zeros((0, 5), np.uint8)) for c, v in h_parts.items()}
    data.basis_counts = basis
    data.eq_global_bits = np.concatenate(g_bits) if g_bits else np.zeros((0, 5), np.uint8)
    data.eq_global_cfg = np.concatenate(g_cfg) if g_cfg else np.zeros(0, dtype=np.int16)

    bad_rows = [int(r["batch_index"]) for r in rows if r["status"] != "ok"]
    data.checks = {
        "batches_planned": planned,
        "batches_ok": len(ok_rows),
        "complete": len(ok_rows) == planned,
        "log_rows_total": len(rows),
        "log_rows_not_ok": bad_rows,
        "batches_with_calibration_change": [b["batch_index"] for b in data.batches if b["calibration_changed"]],
        "counts_memory_mismatches": n_counts_mismatch,
        "decoder_failures": n_decoder_fail,
        "decoder_map": bm.to_dict(),
        "phase0_start": manifest.get("phase0_start"),
        "issues": issues[:200],
    }
    summary_path = campaign_dir / "campaign_summary.json"
    if summary_path.exists():
        data.checks["phase0_end"] = read_json(summary_path).get("phase0_end")
    if require_complete and not data.checks["complete"]:
        raise RuntimeError(f"Kampania niekompletna: {len(ok_rows)}/{planned} paczek "
                           f"(użyj --allow-incomplete do analizy częściowej)")
    return data


def accepted_mask(bits: np.ndarray, active: tuple[int, ...]) -> np.ndarray:
    return (bits[:, list(active)].sum(axis=1) % 2) == 0
