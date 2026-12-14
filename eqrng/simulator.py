"""Wykonawca symulacyjny (Aer) z interfejsem jak IQMExecutor – do testów całego potoku.

Model szumu: asymetryczny błąd odczytu per kubit fizyczny + depolaryzacja CZ.
Dodatkowo (tylko do testów): przestawiona kolejność bitów w `memory`, sztuczne błędy
odpytywania statusu, zadania kończące się błędem, zmiana kalibracji w trakcie serii.
"""

from __future__ import annotations

import datetime as dt
import uuid

from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from .backend import FetchedResult, extract_metrics, utc_now
from .layouts import CZ_PAIRS, N_PHYSICAL, QUBIT_NAMES

QISKIT_POSITIONS = [N_PHYSICAL - 1 - j for j in range(N_PHYSICAL)]


class SimulatedNetworkError(ConnectionError):
    pass


class _SimJob:
    def __init__(self, job_id: str, circuits, shots: int, seed: int, fail: bool, poll_failures: int):
        self.id = job_id
        self.circuits = circuits
        self.shots = shots
        self.seed = seed
        self.fail = fail
        self.poll_failures = poll_failures
        self.polls = 0
        self.timeline: list[dict] = [{"source": "sim", "status": "received", "timestamp": utc_now()}]
        self.result = None


class SimExecutor:
    kind = "sim"

    def __init__(self, p01: dict | None = None, p10: dict | None = None, cz_depolarizing: float = 0.0,
                 memory_positions: list[int] | None = None, seed: int = 12345,
                 poll_failures: dict | None = None, failing_submissions: list[int] | None = None,
                 calibration_change_at_submission: int | None = None, polls_until_done: int = 3):
        """
        p01: {indeks_fizyczny: P(0|1)}, p10: {indeks_fizyczny: P(1|0)} – brak wpisu = 0.
        memory_positions[j]: pozycja bitu kubitu j w napisie `memory` (domyślnie konwencja Qiskit).
        poll_failures: {nr_wysłania: liczba_błędów_odpytania}; failing_submissions: numery wysłań
        kończące się statusem ERROR; numeracja wysłań od 1.
        """
        self.p01 = {int(k): float(v) for k, v in (p01 or {}).items()}
        self.p10 = {int(k): float(v) for k, v in (p10 or {}).items()}
        self.cz_depolarizing = float(cz_depolarizing)
        self.memory_positions = list(memory_positions) if memory_positions else list(QISKIT_POSITIONS)
        if sorted(self.memory_positions) != list(range(N_PHYSICAL)):
            raise ValueError("memory_positions musi być permutacją 0..4")
        self.seed = seed
        self.poll_failures = {int(k): int(v) for k, v in (poll_failures or {}).items()}
        self.failing_submissions = set(failing_submissions or [])
        self.calibration_change_at = calibration_change_at_submission
        self.polls_until_done = polls_until_done
        self.n_submissions = 0
        self.jobs: dict[str, _SimJob] = {}
        self.server_url = "sim://aer"
        self._calset = str(uuid.UUID(int=seed))
        self._noise = self._build_noise()
        self._sim = AerSimulator(noise_model=self._noise)
        from iqm.qiskit_iqm import IQMFakeAdonis

        self._target = IQMFakeAdonis()

    def _build_noise(self) -> NoiseModel:
        nm = NoiseModel(basis_gates=["r", "cz", "id", "measure"])
        for q in range(N_PHYSICAL):
            a, b = self.p10.get(q, 0.0), self.p01.get(q, 0.0)
            if a or b:
                nm.add_readout_error(ReadoutError([[1 - a, a], [b, 1 - b]]), [q])
        if self.cz_depolarizing > 0:
            err = depolarizing_error(self.cz_depolarizing, 2)
            for pair in CZ_PAIRS:
                a, b = sorted(pair)
                nm.add_quantum_error(err, ["cz"], [a, b])
                nm.add_quantum_error(err, ["cz"], [b, a])
        return nm

    # interfejs wykonawcy ---------------------------------------------------------
    @property
    def name(self) -> str:
        return "AerSimulator(IQMFakeAdonis-topology)"

    @property
    def target_backend(self):
        return self._target

    @property
    def backend_calibration_set_id(self) -> str:
        return self._calset

    def reconnect(self) -> None:
        pass

    def ensure_calibration(self, default_calibration_set_id: str | None) -> bool:
        return False

    def architecture(self) -> dict:
        return {
            "backend_name": self.name,
            "server_url": self.server_url,
            "num_qubits": N_PHYSICAL,
            "qubits": list(QUBIT_NAMES),
            "cz_pairs": [[QUBIT_NAMES[a], QUBIT_NAMES[b]] for a, b in sorted(tuple(sorted(p)) for p in CZ_PAIRS)],
            "operation_names": ["r", "cz", "measure", "id"],
            "max_circuits": None,
            "simulation": self.describe_noise(),
        }

    def describe_noise(self) -> dict:
        return {
            "P(0|1)": {QUBIT_NAMES[q]: v for q, v in self.p01.items()},
            "P(1|0)": {QUBIT_NAMES[q]: v for q, v in self.p10.items()},
            "cz_depolarizing": self.cz_depolarizing,
            "memory_positions": self.memory_positions,
        }

    def _quality_metric_set(self) -> dict:
        obs = []
        for q, name in enumerate(QUBIT_NAMES):
            obs.append({"dut_field": f"metrics.ssro.measure.constant.{name}.error_1_to_0",
                        "value": self.p01.get(q, 0.0), "unit": "", "invalid": False})
            obs.append({"dut_field": f"metrics.ssro.measure.constant.{name}.error_0_to_1",
                        "value": self.p10.get(q, 0.0), "unit": "", "invalid": False})
            obs.append({"dut_field": f"metrics.coherence.{name}.t1_time", "value": 3.0e-5, "unit": "s",
                        "invalid": False})
        for pair in sorted(tuple(sorted(p)) for p in CZ_PAIRS):
            a, b = QUBIT_NAMES[pair[0]], QUBIT_NAMES[pair[1]]
            obs.append({"dut_field": f"metrics.irb.cz.{a}__{b}.fidelity",
                        "value": 1.0 - 0.75 * self.cz_depolarizing, "unit": "", "invalid": False})
        return {"calibration_set_id": self._calset, "observations": obs, "simulated": True}

    def calibration_snapshot(self) -> dict:
        qms = self._quality_metric_set()
        return {"t_utc": utc_now(), "calibration_set_id": self._calset, "dynamic_architecture": None,
                "quality_metric_set": qms, "metrics_extracted": extract_metrics(qms)}

    def submit(self, circuits, shots: int) -> _SimJob:
        self.n_submissions += 1
        k = self.n_submissions
        if self.calibration_change_at is not None and k == self.calibration_change_at:
            self._calset = str(uuid.UUID(int=self.seed + k))
        # Aer nadaje obwodom w zadaniu ziarna seed+i, więc ziarna zadań muszą być od siebie daleko.
        job = _SimJob(str(uuid.uuid4()), list(circuits), shots, self.seed + k * 1_000_003,
                      fail=k in self.failing_submissions, poll_failures=self.poll_failures.get(k, 0))
        self.jobs[job.id] = job
        return job

    def retrieve(self, job_id: str) -> _SimJob:
        return self.jobs[job_id]

    @staticmethod
    def job_id(job: _SimJob) -> str:
        return job.id

    def poll(self, job: _SimJob) -> str:
        if job.poll_failures > 0:
            job.poll_failures -= 1
            raise SimulatedNetworkError("symulowany zanik sieci podczas odpytywania")
        job.polls += 1
        if job.fail:
            return "ERROR"
        if job.polls == 1:
            return "QUEUED"
        if job.polls < self.polls_until_done:
            if len(job.timeline) == 1:
                job.timeline.append({"source": "sim", "status": "execution_started", "timestamp": utc_now()})
            return "RUNNING"
        if job.result is None:
            job.result = self._sim.run(job.circuits, shots=job.shots, memory=True,
                                       seed_simulator=job.seed).result()
            job.timeline.append({"source": "sim", "status": "execution_ended", "timestamp": utc_now()})
        return "DONE"

    def _remap(self, s: str) -> str:
        s = s.replace(" ", "")
        bits = [s[QISKIT_POSITIONS[j]] for j in range(N_PHYSICAL)]
        out = ["0"] * N_PHYSICAL
        for j in range(N_PHYSICAL):
            out[self.memory_positions[j]] = bits[j]
        return "".join(out)

    def fetch(self, job: _SimJob, n_circuits: int) -> FetchedResult:
        if job.result is None:
            raise RuntimeError("Wynik niedostępny – zadanie nie jest zakończone")
        memory, counts = [], []
        for i in range(n_circuits):
            mem = [self._remap(s) for s in job.result.get_memory(i)]
            c: dict[str, int] = {}
            for s in mem:
                c[s] = c.get(s, 0) + 1
            memory.append(mem)
            counts.append(c)
        return FetchedResult(memory=memory, counts=counts, calibration_set_id_used=self._calset,
                             server_job_data={"id": job.id, "status": "completed", "timeline": job.timeline,
                                              "simulated": True,
                                              "created": dt.datetime.now(dt.timezone.utc).isoformat()})
