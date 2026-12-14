"""Pętla kampanii: Faza 0, manifest, paczki z pełnym zapisem, dziennik, wznowienie.

Zasady:
* obwody transpilowane raz przed startem, zapisane (QPY) i używane bez zmian, także po wznowieniu;
* błąd sieci podczas odpytywania -> ponowne połączenie i odpytanie TEGO SAMEGO zadania;
  ponowne wysłanie (nowy job_id) tylko gdy wysłanie się nie powiodło albo zadanie
  zakończyło się błędem / anulowaniem; stare job_id trafiają do `retries`;
* identyfikator zadania zapisywany jest w `pending/` zaraz po wysłaniu – po przerwaniu
  programu wznowienie najpierw odbiera to zadanie zamiast wysyłać paczkę ponownie;
* `acquisition_log.csv` jest tylko dopisywany.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .backend import environment_info, utc_now
from .circuits import circuit_for, expected_cz, phase0_circuits
from .decode import (BitMap, Phase0Failure, basis_check, check_unmeasured_zero, counts_match_memory, decode,
                     derive_bitmap)
from .layouts import N_PHYSICAL, CampaignConfig, PlannedBatch, build_plan, job_pattern, round_orders
from .roles import create_seed_file, reveal_seed
from .transpile_fixed import CircuitSpec, load_transpiled, save_transpiled, transpile_fixed

LOG_FIELDS = [
    "batch_index", "round", "position_in_round", "config_id", "part", "n_parts", "job_id",
    "t_submit", "t_first_running", "t_done", "t_result",
    "calibration_set_id_before", "calibration_set_id_after", "calibration_set_id_used",
    "calibration_changed", "n_circuits", "shots_per_circuit", "shots_total", "n_retries",
    "n_network_events", "status", "file",
]

DONE_STATUSES = {"DONE", "COMPLETED"}
FAILED_STATUSES = {"ERROR", "FAILED", "CANCELLED"}


class CampaignStopped(RuntimeError):
    pass


class _SimulatedCrash(RuntimeError):
    """Tylko do testów: przerwanie programu zaraz po wysłaniu zadania."""


# Zapis plików -------------------------------------------------------------------

def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)


def write_json(path: Path, obj, gz: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    opener = (lambda p: gzip.open(p, "wt", encoding="utf-8")) if gz else (lambda p: open(p, "w", encoding="utf-8"))
    with opener(tmp) as f:
        json.dump(obj, f, ensure_ascii=False, default=_json_default, indent=None if gz else 1)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def append_log_row(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Wykonanie jednego zadania z obsługą błędów ----------------------------------------

@dataclass
class JobOutcome:
    job_id: str
    fetched: object
    t_submit: str
    t_first_running: str | None
    t_done: str | None
    t_result: str
    calibration_before: dict
    calibration_after: dict
    backend_calibration_set_id: str | None
    backend_recreated_for_calibration: bool
    retries: list[dict]
    network_events: list[dict]
    status_history: list[dict]
    resumed_from_pending: bool


def execute_job(executor, circuits: list, shots: int, bcfg: dict, log: Callable[[str], None],
                pending_path: Path | None = None, pending_meta: dict | None = None,
                crash_after_submit: bool = False) -> JobOutcome:
    poll_s = float(bcfg.get("poll_interval_s", 2))
    retry_s = float(bcfg.get("retry_delay_s", 15))
    max_status = int(bcfg.get("max_status_retries", 50))
    max_submit = int(bcfg.get("max_submit_retries", 10))

    retries: list[dict] = []
    events: list[dict] = []
    resume = None
    if pending_path is not None and pending_path.exists():
        resume = read_json(pending_path)
        retries = list(resume.get("retries", []))
        log(f"  [WZNOWIENIE] odbieranie wcześniej wysłanego zadania {resume['job_id']}")
    submits = len(retries)

    while True:
        job = None
        if resume is not None:
            cal_before = resume["calibration_before"]
            recreated = bool(resume.get("backend_recreated_for_calibration", False))
            t_submit = resume["t_submit"]
            job_id = resume["job_id"]
            try:
                job = executor.retrieve(job_id)
            except Exception as exc:
                events.append({"t": utc_now(), "stage": "retrieve_pending", "job_id": job_id, "error": repr(exc)[:500]})
                retries.append({"job_id": job_id, "reason": "nie udało się odebrać zadania po wznowieniu",
                                "error": repr(exc)[:500], "t": utc_now()})
                resume = None
                continue
            resumed = True
        else:
            resumed = False
            cal_before = executor.calibration_snapshot()
            recreated = executor.ensure_calibration(cal_before.get("calibration_set_id"))
            if recreated:
                log(f"  Domyślna kalibracja serwera zmieniona -> nowy obiekt backendu "
                    f"({cal_before.get('calibration_set_id')})")
            t_submit = utc_now()
            try:
                job = executor.submit(circuits, shots)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                submits += 1
                retries.append({"job_id": None, "reason": "błąd wysłania", "error": repr(exc)[:500], "t": t_submit})
                log(f"  [BŁĄD WYSŁANIA {submits}/{max_submit}] {exc!r}"[:300])
                if submits > max_submit:
                    raise CampaignStopped("Przekroczono limit ponownych wysłań paczki") from exc
                time.sleep(retry_s)
                _safe_reconnect(executor, events)
                continue
            job_id = executor.job_id(job)
            if pending_path is not None:
                write_json(pending_path, {**(pending_meta or {}), "job_id": job_id, "t_submit": t_submit,
                                          "retries": retries, "calibration_before": cal_before,
                                          "backend_recreated_for_calibration": recreated}, gz=True)
            log(f"  wysłano zadanie {job_id}")
            if crash_after_submit:
                raise _SimulatedCrash(job_id)

        # odpytywanie statusu co poll_s sekund
        t_first_running = t_done = None
        history: list[dict] = []
        failures = total_failures = 0
        final = None
        while True:
            try:
                st = executor.poll(job)
                failures = 0
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                failures += 1
                total_failures += 1
                events.append({"t": utc_now(), "stage": "poll", "job_id": job_id, "error": repr(exc)[:500]})
                if total_failures > 10 * max_status:
                    raise CampaignStopped(f"Zadanie {job_id}: trwały brak łączności") from exc
                time.sleep(retry_s)
                if failures >= max_status:
                    failures = 0
                    if _safe_reconnect(executor, events):
                        try:
                            job = executor.retrieve(job_id)
                        except Exception as exc2:
                            events.append({"t": utc_now(), "stage": "retrieve", "job_id": job_id,
                                           "error": repr(exc2)[:500]})
                continue
            now = utc_now()
            if not history or history[-1]["status"] != st:
                history.append({"status": st, "t": now})
            if st == "RUNNING" and t_first_running is None:
                t_first_running = now
            if st in DONE_STATUSES:
                t_done = now
                final = "done"
                break
            if st in FAILED_STATUSES:
                final = st
                break
            time.sleep(poll_s)

        if final != "done":
            err = None
            try:
                err = getattr(job, "error_message", lambda: None)()
            except Exception:
                pass
            submits += 1
            retries.append({"job_id": job_id, "reason": f"status {final}", "error": str(err)[:1000] if err else None,
                            "t": utc_now(), "status_history": history})
            log(f"  [ZADANIE {job_id} -> {final}] ponowne wysłanie ({submits}/{max_submit})")
            if submits > max_submit:
                raise CampaignStopped("Przekroczono limit ponownych wysłań paczki")
            resume = None
            continue

        fetched = None
        for attempt in range(1, max_status + 1):
            try:
                fetched = executor.fetch(job, len(circuits))
                break
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                events.append({"t": utc_now(), "stage": "fetch", "job_id": job_id, "error": repr(exc)[:500]})
                if attempt == max_status:
                    raise CampaignStopped(f"Nie udało się pobrać wyniku zadania {job_id}") from exc
                time.sleep(retry_s)
                if _safe_reconnect(executor, events):
                    try:
                        job = executor.retrieve(job_id)
                    except Exception:
                        pass
        t_result = utc_now()
        cal_after = executor.calibration_snapshot()
        return JobOutcome(job_id=job_id, fetched=fetched, t_submit=t_submit, t_first_running=t_first_running,
                          t_done=t_done, t_result=t_result, calibration_before=cal_before,
                          calibration_after=cal_after, backend_calibration_set_id=executor.backend_calibration_set_id,
                          backend_recreated_for_calibration=recreated, retries=retries, network_events=events,
                          status_history=history, resumed_from_pending=resumed)


def _safe_reconnect(executor, events: list) -> bool:
    try:
        executor.reconnect()
        events.append({"t": utc_now(), "stage": "reconnect", "ok": True})
        return True
    except Exception as exc:
        events.append({"t": utc_now(), "stage": "reconnect", "ok": False, "error": repr(exc)[:500]})
        return False


def _calibration_ids(outcome: JobOutcome) -> tuple[str | None, str | None, str | None, bool]:
    before = outcome.calibration_before.get("calibration_set_id")
    after = outcome.calibration_after.get("calibration_set_id")
    used = outcome.fetched.calibration_set_id_used
    changed = (before != after) or (used is not None and before is not None and used != before)
    return before, after, used, bool(changed)


# Faza 0 ----------------------------------------------------------------------------

def run_phase0(executor, phase0_cfg: dict, bcfg: dict, out_dir: Path, label: str, criterion: str = "strict",
               log: Callable[[str], None] = print) -> tuple[BitMap, dict, Path]:
    log(f"[Faza 0 / {label}] 6 obwodów x {phase0_cfg['shots_per_circuit']} strzałów")
    raw = phase0_circuits()
    specs = [CircuitSpec(key=f"P0/{c.name}", circuit=c, active=tuple(range(N_PHYSICAL)), expected_cz=0) for c in raw]
    tcfg = bcfg.get("transpile", {})
    circuits, records = transpile_fixed(specs, executor.target_backend, tcfg.get("optimization_level", 1),
                                        tcfg.get("seed_transpiler", 0))
    shots = int(phase0_cfg["shots_per_circuit"])
    out = execute_job(executor, circuits, shots, bcfg, log)
    x_on = [c.metadata["x_on"] for c in raw]
    bm, report = derive_bitmap(out.fetched.memory, x_on, float(phase0_cfg.get("min_fraction", 0.9)), criterion,
                               float(phase0_cfg.get("min_lift", 0.3)), float(phase0_cfg.get("max_crosstalk", 0.1)))
    before, after, used, changed = _calibration_ids(out)
    stamp = out.t_result.replace(":", "").replace("-", "").replace(".", "")
    path = out_dir / f"phase0_{label}_{stamp}.json.gz"
    write_json(path, {
        "label": label, "executor": executor.kind, "backend_name": executor.name,
        "server_url": executor.server_url, "job_id": out.job_id, "shots_per_circuit": shots,
        "timestamps": {"t_submit": out.t_submit, "t_first_running": out.t_first_running, "t_done": out.t_done,
                       "t_result": out.t_result},
        "calibration_set_id_before": before, "calibration_set_id_after": after, "calibration_set_id_used": used,
        "calibration_changed": changed, "calibration_before": out.calibration_before,
        "calibration_after": out.calibration_after, "retries": out.retries, "network_events": out.network_events,
        "server_job_data": out.fetched.server_job_data,
        "circuits": [{"name": c.name, "x_on": c.metadata["x_on"], "initial_layout": r["initial_layout"],
                      "final_layout": r["final_layout"], "qasm3": r["qasm3"], "count_ops": r["count_ops"],
                      "counts": out.fetched.counts[i], "memory": out.fetched.memory[i]}
                     for i, (c, r) in enumerate(zip(circuits, records))],
        "report": report, "environment": environment_info(),
    }, gz=True)
    log(f"[Faza 0 / {label}] mapa kubit->pozycja: {report['map']['by_qubit']}; {report['qiskit_convention_assertion']}")
    for q, d in report["qubits"].items():
        log(f"    {q}: pozycja {d['position']}, dokładnie jedna jedynka na tej pozycji: "
            f"{d['fraction_exactly_one_at_position']:.4f}, przyrost {max(d['lift_vs_empty']):.4f}")
    if not report["passed"]:
        log("[Faza 0] STOP: " + "; ".join(report["failures"]))
        raise Phase0Failure("; ".join(report["failures"]) + f" (plik: {path})")
    return bm, report, path


# Kampania --------------------------------------------------------------------------

class CampaignRunner:
    def __init__(self, cc: CampaignConfig, executor, bcfg: dict, phase0_cfg: dict, data_root: Path,
                 secrets_dir: Path, phase0_criterion: str = "strict", log: Callable[[str], None] = print,
                 allow_after_failure: bool = False):
        self.cc = cc
        self.ex = executor
        self.bcfg = bcfg
        self.p0cfg = phase0_cfg
        self.dir = data_root / cc.campaign
        self.secrets_dir = secrets_dir
        self.criterion = phase0_criterion
        self.log = log
        self.allow_after_failure = allow_after_failure
        self.plan = build_plan(cc)
        self.manifest_path = self.dir / "campaign_manifest.json"
        self.log_path = self.dir / "acquisition_log.csv"
        self.manifest: dict | None = None
        self.bitmap: BitMap | None = None
        self.circuits: list = []
        self.records: list[dict] = []
        self.key_index: dict[str, int] = {}

    # przygotowanie ---------------------------------------------------------------
    def _specs(self) -> list[CircuitSpec]:
        specs = []
        for cfg in self.cc.configurations:
            seen = set()
            for kind, idx in job_pattern(cfg):
                key = f"{cfg.id}/{kind}/{idx}"
                if key in seen:
                    continue
                seen.add(key)
                specs.append(CircuitSpec(key=key, circuit=circuit_for(cfg, kind, idx), active=cfg.active,
                                         expected_cz=expected_cz(kind, cfg.n)))
        return specs

    def prepare(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        if self.manifest_path.exists():
            self._prepare_resume()
        else:
            self._prepare_fresh()
        self.key_index = {r["key"]: i for i, r in enumerate(self.records)}

    def _prepare_fresh(self) -> None:
        self.log(f"=== Kampania {self.cc.campaign}: start ({len(self.plan)} paczek) ===")
        bm, report, p0path = run_phase0(self.ex, self.p0cfg, self.bcfg, self.dir / "phase0", "start",
                                        self.criterion, self.log)
        tcfg = self.bcfg.get("transpile", {})
        circuits, records = transpile_fixed(self._specs(), self.ex.target_backend,
                                            tcfg.get("optimization_level", 1), tcfg.get("seed_transpiler", 0))
        tinfo = save_transpiled(circuits, records, self.dir / "transpiled",
                                {"campaign": self.cc.campaign, "backend": self.ex.name, "created_utc": utc_now(),
                                 "settings": {"initial_layout": "identity [0,1,2,3,4]", "layout_method": "trivial",
                                              "routing_method": "none", **tcfg}})
        commit = create_seed_file(self.secrets_dir, self.cc.campaign, fresh=True)
        n = self.cc.n_qubits
        per_job = 2 ** (n + 1) + 2
        eq_per_job = 2 ** n + 1
        n_jobs_logical = self.cc.rounds * len(self.cc.configurations)
        bcfg_public = {k: v for k, v in self.bcfg.items() if "token" not in k.lower()}
        self.manifest = {
            "campaign": self.cc.campaign,
            "created_utc": utc_now(),
            "status": "w toku",
            "config": self.cc.to_dict(),
            "config_fingerprint": self.cc.fingerprint(),
            "planned_batches": len(self.plan),
            "planned_logical_jobs": n_jobs_logical,
            "circuits_per_logical_job": per_job,
            "eq_copies_per_logical_job": eq_per_job,
            "planned_shots_total": n_jobs_logical * per_job * self.cc.shots_per_circuit,
            "planned_eq_shots_total": n_jobs_logical * eq_per_job * self.cc.shots_per_circuit,
            "round_order_seed": self.cc.round_order_seed,
            "round_orders": round_orders(self.cc),
            "plan": [b.to_dict() for b in self.plan],
            "roles_seed_sha256": commit,
            "roles_seed_note": "ziarno 256-bit z secrets, ujawniane w roles_seed_reveal.json po zakończeniu kampanii",
            "executor": self.ex.kind,
            "backend_name": self.ex.name,
            "server_url": self.ex.server_url,
            "architecture": self.ex.architecture(),
            "environment": environment_info(),
            "backend_config": bcfg_public,
            "phase0_config": self.p0cfg,
            "phase0_criterion": self.criterion,
            "phase0_start": {"file": str(p0path.relative_to(self.dir)), "map": report["map"],
                             "passed": report["passed"]},
            "decoder": bm.to_dict(),
            "transpiled": tinfo,
            "circuit_keys": [r["key"] for r in records],
        }
        write_json(self.manifest_path, self.manifest)
        self.bitmap, self.circuits, self.records = bm, circuits, records
        self.log(f"Manifest zapisany; zobowiązanie ziarna ról SHA-256 = {commit}")

    def _prepare_resume(self) -> None:
        self.manifest = read_json(self.manifest_path)
        if self.manifest["config_fingerprint"] != self.cc.fingerprint():
            raise CampaignStopped("Konfiguracja kampanii różni się od zapisanej w manifeście – wznowienie zablokowane")
        if [b.to_dict() for b in self.plan] != self.manifest["plan"]:
            raise CampaignStopped("Plan kampanii różni się od zapisanego w manifeście")
        self.circuits, self.records = load_transpiled(self.dir / "transpiled", self.manifest["transpiled"]["qpy_sha256"])
        self.bitmap = BitMap.from_dict(self.manifest["decoder"])
        if self.manifest.get("status") == "zakończona":
            return
        self.log(f"=== Kampania {self.cc.campaign}: wznowienie ===")
        bm, _, p0path = run_phase0(self.ex, self.p0cfg, self.bcfg, self.dir / "phase0", "resume",
                                   self.manifest.get("phase0_criterion", self.criterion), self.log)
        if bm.positions != self.bitmap.positions:
            raise CampaignStopped(f"Mapa bitów po wznowieniu {bm.positions} różni się od startowej "
                                  f"{self.bitmap.positions} (plik {p0path})")

    # stan --------------------------------------------------------------------------
    def completed_batches(self) -> set[int]:
        rows = read_log(self.log_path)
        ok = {int(r["batch_index"]) for r in rows if r["status"] == "ok"}
        bad = [int(r["batch_index"]) for r in rows if r["status"] != "ok" and int(r["batch_index"]) not in ok]
        if bad and not self.allow_after_failure:
            raise CampaignStopped(f"W dzienniku są paczki z błędem kontroli {bad}; sprawdź dane i uruchom ponownie "
                                  f"z --allow-after-failure, aby je powtórzyć")
        return ok

    # pętla ------------------------------------------------------------------------
    def run(self, max_batches: int | None = None, crash_after_submit_of: int | None = None) -> dict:
        if self.manifest is None:
            self.prepare()
        if self.manifest.get("status") == "zakończona":
            self.log("Kampania już zakończona.")
            return self.manifest
        done = self.completed_batches()
        todo = [b for b in self.plan if b.batch_index not in done]
        self.log(f"Wykonane paczki: {len(done)}/{len(self.plan)}; do wykonania: {len(todo)}")
        for count, batch in enumerate(todo, start=1):
            if max_batches is not None and count > max_batches:
                self.log(f"Zatrzymano po {max_batches} paczkach (na żądanie).")
                return self.manifest
            self._run_batch(batch, crash=(crash_after_submit_of == batch.batch_index))
        return self._finish()

    def _run_batch(self, batch: PlannedBatch, crash: bool = False) -> None:
        cfg = self.cc.config_by_id(batch.config_id)
        keys = [f"{cfg.id}/{kind}/{idx}" for kind, idx in batch.circuits]
        circuits = [self.circuits[self.key_index[k]] for k in keys]
        shots = self.cc.shots_per_circuit
        self.log(f"--- Paczka {batch.batch_index}/{len(self.plan)} | runda {batch.round} | {cfg.id} "
                 f"(część {batch.part}/{batch.n_parts}) | {len(circuits)} obwodów x {shots} ---")
        pending = self.dir / "pending" / f"batch_{batch.batch_index:04d}.json.gz"
        out = execute_job(self.ex, circuits, shots, self.bcfg, self.log, pending_path=pending,
                          pending_meta={"batch_index": batch.batch_index, "config_id": cfg.id},
                          crash_after_submit=crash)
        before, after, used, changed = _calibration_ids(out)

        entries, problems = [], []
        n_basis_ok = n_basis = 0
        for pos, ((kind, idx), key) in enumerate(zip(batch.circuits, keys)):
            mem = out.fetched.memory[pos]
            cnt = out.fetched.counts[pos]
            rec = self.records[self.key_index[key]]
            checks = {"n_shots": len(mem), "shots_ok": len(mem) == shots,
                      "counts_match_memory": counts_match_memory(cnt, mem)}
            bits = decode(mem, self.bitmap)
            checks["unmeasured_bits_zero"] = check_unmeasured_zero(bits, cfg.active)
            if kind == "B":
                bc = basis_check(bits, cfg, idx)
                checks["basis"] = bc
                n_basis += 1
                n_basis_ok += bc["ok"]
                if not bc["ok"]:
                    problems.append(f"B_{idx}: najczęstszy wynik {bc['most_frequent']} != {idx}")
            for name in ("shots_ok", "counts_match_memory", "unmeasured_bits_zero"):
                if not checks[name]:
                    problems.append(f"{key}: kontrola {name} niespełniona")
            entries.append({"position": pos, "key": key, "kind": kind, "index": idx, "name": rec["name"],
                            "initial_layout": rec["initial_layout"], "final_layout": rec["final_layout"],
                            "checks": checks, "counts": cnt, "memory": mem})
        status = "ok" if not problems else ("decoder_fail" if any(p.startswith("B_") for p in problems)
                                            else "data_inconsistent")
        path = self.dir / f"batch_{batch.batch_index:04d}.json.gz"
        if path.exists():
            path.rename(path.with_name(f"batch_{batch.batch_index:04d}_rejected_{int(time.time())}.json.gz"))
        doc = {
            "campaign": self.cc.campaign, **batch.to_dict(), "configuration": cfg.describe(),
            "job_id": out.job_id, "retries": out.retries, "n_retries": len(out.retries),
            "network_events": out.network_events, "resumed_from_pending": out.resumed_from_pending,
            "shots_per_circuit": shots, "n_circuits": len(circuits),
            "timestamps": {"t_submit": out.t_submit, "t_first_running": out.t_first_running, "t_done": out.t_done,
                           "t_result": out.t_result},
            "status_history": out.status_history, "server_job_data": out.fetched.server_job_data,
            "calibration_set_id_before": before, "calibration_set_id_after": after,
            "calibration_set_id_used": used, "backend_calibration_set_id": out.backend_calibration_set_id,
            "backend_recreated_for_calibration": out.backend_recreated_for_calibration,
            "calibration_changed": changed, "calibration_before": out.calibration_before,
            "calibration_after": out.calibration_after, "decoder": self.bitmap.to_dict(),
            "checks_summary": {"basis_ok": n_basis_ok, "basis_total": n_basis, "problems": problems},
            "status": status, "circuits": entries,
        }
        write_json(path, doc, gz=True)
        append_log_row(self.log_path, {
            "batch_index": batch.batch_index, "round": batch.round, "position_in_round": batch.position_in_round,
            "config_id": cfg.id, "part": batch.part, "n_parts": batch.n_parts, "job_id": out.job_id,
            "t_submit": out.t_submit, "t_first_running": out.t_first_running or "", "t_done": out.t_done or "",
            "t_result": out.t_result, "calibration_set_id_before": before or "",
            "calibration_set_id_after": after or "", "calibration_set_id_used": used or "",
            "calibration_changed": int(changed), "n_circuits": len(circuits), "shots_per_circuit": shots,
            "shots_total": len(circuits) * shots, "n_retries": len(out.retries),
            "n_network_events": len(out.network_events), "status": status, "file": path.name,
        })
        if pending.exists():
            pending.unlink()
        self.log(f"  zapisano {path.name}: status={status}, stany bazowe {n_basis_ok}/{n_basis}, "
                 f"kalibracja {before} -> {after}{' (ZMIANA)' if changed else ''}")
        if status != "ok":
            raise CampaignStopped(f"Paczka {batch.batch_index}: {status}: " + "; ".join(problems[:5]))

    def _finish(self) -> dict:
        done = self.completed_batches()
        if len(done) != len(self.plan):
            raise CampaignStopped(f"Wykonano {len(done)} z {len(self.plan)} paczek")
        bm, report, p0path = run_phase0(self.ex, self.p0cfg, self.bcfg, self.dir / "phase0", "end",
                                        self.manifest.get("phase0_criterion", self.criterion), self.log)
        same = bm.positions == self.bitmap.positions
        reveal = reveal_seed(self.secrets_dir, self.cc.campaign, self.dir, self.manifest["roles_seed_sha256"])
        rows = read_log(self.log_path)
        summary = {
            "campaign": self.cc.campaign, "finished_utc": utc_now(),
            "batches_planned": len(self.plan), "batches_ok": len(done),
            "batches_with_calibration_change": sorted(int(r["batch_index"]) for r in rows
                                                      if r["status"] == "ok" and r["calibration_changed"] == "1"),
            "phase0_end": {"file": str(p0path.relative_to(self.dir)), "map": report["map"],
                           "same_as_start": same},
            "roles_seed_revealed": True, "roles_seed_sha256": reveal["sha256"],
        }
        write_json(self.dir / "campaign_summary.json", summary)
        self.manifest["status"] = "zakończona"
        self.manifest["finished_utc"] = summary["finished_utc"]
        write_json(self.manifest_path, self.manifest)
        self.log(f"=== Kampania {self.cc.campaign} zakończona: {len(done)}/{len(self.plan)} paczek; "
                 f"mapa bitów na końcu {'ZGODNA' if same else 'NIEZGODNA'} ze startową ===")
        if not same:
            raise CampaignStopped("Mapa bitów z Fazy 0 na końcu kampanii różni się od startowej")
        return self.manifest
