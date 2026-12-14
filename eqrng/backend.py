"""Połączenie z IQM Odra 5, wersje pakietów, architektura, kalibracja (przed/po paczce).

Token czytany jest z `token.env` i trafia wyłącznie do zmiennej środowiskowej IQM_TOKEN
procesu; nie jest nigdzie zapisywany ani wypisywany.
"""

from __future__ import annotations

import datetime as dt
import os
import platform
import re
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import dotenv

from .layouts import QUBIT_NAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def utc_now() -> str:
    """Znacznik czasu UTC, ISO 8601, milisekundy."""
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _pkg_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def git_info(root: Path = PROJECT_ROOT) -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=20)

    try:
        head = run("rev-parse", "HEAD")
        if head.returncode != 0:
            return {"commit": None, "dirty": None, "note": head.stderr.strip()[:200]}
        status = run("status", "--porcelain", "--", "eqrng", "run_phase0.py",
                     "run_campaign.py", "run_analysis.py", "config")
        return {"commit": head.stdout.strip(), "dirty": bool(status.stdout.strip())}
    except Exception as exc:  # brak gita w systemie
        return {"commit": None, "dirty": None, "note": str(exc)[:200]}


def environment_info() -> dict:
    qiskit_iqm_version = _pkg_version("qiskit-iqm")
    if qiskit_iqm_version is None:
        qiskit_iqm_version = f"w pakiecie iqm-client {_pkg_version('iqm-client')} (iqm.qiskit_iqm)"
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "qiskit": _pkg_version("qiskit"),
        "qiskit-iqm": qiskit_iqm_version,
        "iqm-client": _pkg_version("iqm-client"),
        "qiskit-aer": _pkg_version("qiskit-aer"),
        "numpy": _pkg_version("numpy"),
        "scipy": _pkg_version("scipy"),
        "git": git_info(),
    }


def _dump(model) -> Any:
    if model is None:
        return None
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json")
    return model


# Wyciąganie metryk z surowego JSON-a zestawu metryk jakości ---------------------

_QB = r"(QB\d+)"


def extract_metrics(quality_metric_set: dict | None) -> dict:
    """Wybrane metryki per kubit i para CZ, dopasowane po nazwach pól (najlepsza próba).

    Surowy JSON zostaje zapisany niezależnie; tu tylko wygodny podgląd. Dla każdej
    wartości zapisywana jest nazwa pola, z którego pochodzi.
    """
    out: dict = {"qubits": {}, "cz": {}, "matched_fields": 0}
    if not quality_metric_set:
        return out
    for obs in quality_metric_set.get("observations", []):
        name = str(obs.get("dut_field", ""))
        val = obs.get("value")
        if not isinstance(val, (int, float)) or obs.get("invalid"):
            continue
        low = name.lower()
        pair = re.search(_QB + r"__" + _QB, name)
        if pair and "cz" in low:
            key = f"{pair.group(1)}__{pair.group(2)}"
            d = out["cz"].setdefault(key, {})
            if "fidelity" in low:
                d.setdefault("fidelity", {})[name] = val
            elif "error" in low:
                d.setdefault("error", {})[name] = val
            out["matched_fields"] += 1
            continue
        single = re.search(_QB, name)
        if not single or pair:
            continue
        d = out["qubits"].setdefault(single.group(1), {})
        if "t1" in low:
            d.setdefault("T1", {})[name] = val
        elif "t2" in low:
            d.setdefault("T2", {})[name] = val
        elif "error_1_to_0" in low or re.search(r"p\(?0\|1\)?", low):
            d.setdefault("P(0|1)", {})[name] = val
        elif "error_0_to_1" in low or re.search(r"p\(?1\|0\)?", low):
            d.setdefault("P(1|0)", {})[name] = val
        elif ("measure" in low or "readout" in low or "ssro" in low) and "fidelity" in low:
            d.setdefault("readout_fidelity", {})[name] = val
        elif ("prx" in low or "rb" in low or "single" in low) and "fidelity" in low:
            d.setdefault("fidelity_1q", {})[name] = val
        else:
            continue
        out["matched_fields"] += 1
    return out


def cz_error_from_metrics(extracted: dict, pair: tuple[str, str]) -> float | None:
    """eps_CZ = 1 - F_CZ dla pary (obie orientacje); None, gdy brak metryki.

    Odra 5 podaje dla pary zarówno IRB samej bramki CZ, jak i RB Cliffordów 2-kubitowych
    (uz_cz, kilka bramek na Clifford); błąd CZ to wyłącznie IRB, reszta tylko awaryjnie.
    """
    fid, err = {}, {}
    for key in (f"{pair[0]}__{pair[1]}", f"{pair[1]}__{pair[0]}"):
        d = extracted.get("cz", {}).get(key) or {}
        fid.update(d.get("fidelity", {}))
        err.update(d.get("error", {}))
    for pick in (lambda n: ".irb.cz" in n, lambda n: "clifford" not in n, lambda n: True):
        vals = [v for n, v in fid.items() if pick(n)]
        if vals:
            return float(1.0 - sum(vals) / len(vals))
        vals = [v for n, v in err.items() if pick(n)]
        if vals:
            return float(sum(vals) / len(vals))
    return None


# Wspólny interfejs wykonawcy -----------------------------------------------------

@dataclass
class FetchedResult:
    memory: list[list[str]]                 # per obwód, per strzał
    counts: list[dict[str, int]]
    calibration_set_id_used: str | None
    server_job_data: dict | None             # m.in. timeline po stronie serwera
    raw_status: str = "DONE"
    extra: dict = field(default_factory=dict)


class ExecutorError(RuntimeError):
    pass


class IQMExecutor:
    """Wykonawca na IQM Odra 5 (qiskit-iqm). Bez transpilacji – obwody muszą być fizyczne."""

    kind = "iqm"

    def __init__(self, backend_cfg: dict, project_root: Path = PROJECT_ROOT):
        self.cfg = backend_cfg
        self.project_root = project_root
        self.server_url: str | None = None
        self.backend = None
        self._connect()

    def _load_env(self) -> str:
        env_path = Path(self.cfg.get("env_file", "token.env"))
        if not env_path.is_absolute():
            env_path = self.project_root / env_path
        if not env_path.is_file():
            raise FileNotFoundError(f"Brak pliku {env_path.name} w katalogu projektu")
        values = dotenv.dotenv_values(env_path)
        token = values.get("IQM_TOKEN")
        if not token:
            raise ValueError(f"Brak zmiennej IQM_TOKEN w {env_path.name}")
        os.environ["IQM_TOKEN"] = token
        return values.get("IQM_SERVER_URL") or values.get("SERVER") or self.cfg["default_server_url"]

    def _connect(self) -> None:
        from iqm.qiskit_iqm import IQMProvider

        self.server_url = self._load_env()
        provider = IQMProvider(self.server_url)
        self.backend = provider.get_backend()
        idx = {i: self.backend.index_to_qubit_name(i) for i in range(self.backend.num_qubits)}
        expected = {i: n for i, n in enumerate(QUBIT_NAMES)}
        if idx != expected:
            raise ExecutorError(f"Nieoczekiwane nazwy kubitów backendu: {idx}")

    def reconnect(self) -> None:
        self._connect()

    @property
    def name(self) -> str:
        return str(self.backend.name)

    @property
    def target_backend(self):
        return self.backend

    @property
    def backend_calibration_set_id(self) -> str | None:
        cid = getattr(self.backend, "_calibration_set_id", None)
        return str(cid) if cid is not None else None

    def architecture(self) -> dict:
        client = self.backend.client
        target = self.backend.target
        cz = sorted({tuple(sorted(q)) for q in target.qargs_for_operation_name("cz")})
        info = {
            "backend_name": self.name,
            "server_url": self.server_url,
            "num_qubits": self.backend.num_qubits,
            "qubits": [self.backend.index_to_qubit_name(i) for i in range(self.backend.num_qubits)],
            "cz_pairs": [[self.backend.index_to_qubit_name(a), self.backend.index_to_qubit_name(b)] for a, b in cz],
            "operation_names": list(target.operation_names),
            "max_circuits": self.backend.max_circuits,
        }
        for key, fn in (("static_architecture", client.get_static_quantum_architecture),
                        ("about", client.get_about)):
            try:
                info[key] = _dump(fn())
            except Exception as exc:
                info[key] = {"error": repr(exc)[:500]}
        return info

    def calibration_snapshot(self) -> dict:
        client = self.backend.client
        snap: dict = {"t_utc": utc_now()}
        try:
            dqa = client.get_dynamic_quantum_architecture(None)
            snap["calibration_set_id"] = str(dqa.calibration_set_id)
            snap["dynamic_architecture"] = _dump(dqa)
        except Exception as exc:
            snap["calibration_set_id"] = None
            snap["error_dqa"] = repr(exc)[:500]
        try:
            cid = snap.get("calibration_set_id")
            qms = client.get_quality_metric_set(uuid.UUID(cid) if cid else None)
            snap["quality_metric_set"] = _dump(qms)
        except Exception as exc:
            snap["quality_metric_set"] = None
            snap["error_quality_metrics"] = repr(exc)[:500]
        snap["metrics_extracted"] = extract_metrics(snap.get("quality_metric_set"))
        return snap

    def ensure_calibration(self, default_calibration_set_id: str | None) -> bool:
        """Gdy domyślna kalibracja serwera różni się od przypiętej w backendzie, odtwórz backend."""
        if not self.cfg.get("follow_default_calibration", True) or default_calibration_set_id is None:
            return False
        if default_calibration_set_id != self.backend_calibration_set_id:
            self._connect()
            return True
        return False

    def submit(self, circuits, shots: int):
        return self.backend.run(circuits, shots=shots)

    def retrieve(self, job_id: str):
        return self.backend.retrieve_job(job_id)

    @staticmethod
    def job_id(job) -> str:
        return str(job.job_id())

    @staticmethod
    def poll(job) -> str:
        status = job.status()
        return status.name if hasattr(status, "name") else str(status)

    def fetch(self, job, n_circuits: int) -> FetchedResult:
        result = job.result(timeout=float(self.cfg.get("result_timeout_s", 600)))
        if not result.success:
            raise ExecutorError(f"Zadanie {self.job_id(job)} bez wyniku: {job.error_message()}")
        memory = [list(result.get_memory(i)) for i in range(n_circuits)]
        counts = [dict(result.get_counts(i)) for i in range(n_circuits)]
        job_data = None
        cal_used = None
        try:
            jd = job._job_tracker.job_data
            job_data = _dump(jd)
            if jd.compilation is not None and jd.compilation.calibration_set_id is not None:
                cal_used = str(jd.compilation.calibration_set_id)
        except Exception as exc:
            job_data = {"error": repr(exc)[:500]}
        return FetchedResult(memory=memory, counts=counts, calibration_set_id_used=cal_used,
                             server_job_data=job_data)


def make_executor(kind: str, backend_cfg: dict, sim_options: dict | None = None):
    if kind == "iqm":
        return IQMExecutor(backend_cfg)
    if kind == "sim":
        from .simulator import SimExecutor

        return SimExecutor(**(sim_options or {}))
    raise ValueError(f"Nieznany wykonawca: {kind}")
