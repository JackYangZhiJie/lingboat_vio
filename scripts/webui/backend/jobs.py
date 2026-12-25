"""Thread-safe async subprocess runner with an exclusive GPU job lock."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from .common import MAX_JOBS, MAX_LOGS
except ImportError:
    from common import MAX_JOBS, MAX_LOGS


@dataclass
class Job:
    job_id: str
    action_id: str
    label: str
    argv: list[str]
    uses_gpu: bool
    status: str = "running"
    returncode: int | None = None
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_LOGS))
    proc: subprocess.Popen[str] | None = None

    def summary(self, *, with_logs: bool = False, since: int = 0) -> dict[str, Any]:
        log_list = list(self.logs)
        out: dict[str, Any] = {
            "id": self.job_id,
            "action_id": self.action_id,
            "label": self.label,
            "cmd": " ".join(self.argv),
            "uses_gpu": self.uses_gpu,
            "status": self.status,
            "returncode": self.returncode,
            "duration_s": round((self.ended_at or time.time()) - self.started_at, 1),
            "log_count": len(log_list),
        }
        if with_logs:
            out["logs"] = log_list[max(0, since):]
        return out


class JobManager:
    """Thread-safe async subprocess runner with an exclusive GPU job lock."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._order: deque[str] = deque(maxlen=MAX_JOBS)

    def start(self, action_id: str, label: str, argv: list[str], *, uses_gpu: bool = False) -> Job:
        with self._lock:
            if uses_gpu:
                for j in self._jobs.values():
                    if j.uses_gpu and j.status == "running":
                        raise RuntimeError(f"GPU 任务互斥：当前已有 [{j.label}]（#{j.job_id}）在运行。")
            jid = uuid.uuid4().hex[:8]
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
            kw: dict[str, Any] = (
                {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
                if os.name == "nt"
                else {"start_new_session": True}
            )
            proc = subprocess.Popen(
                argv,
                cwd=str(self.root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                shell=False,
                env=env,
                **kw,
            )
            job = Job(jid, action_id, label, argv, uses_gpu, proc=proc)
            self._jobs[jid] = job
            self._order.append(jid)
            if len(self._jobs) > MAX_JOBS:
                for old in [k for k in self._jobs if k not in self._order]:
                    self._jobs.pop(old, None)
        threading.Thread(target=self._watch, args=(job,), daemon=True).start()
        return job

    def _watch(self, job: Job) -> None:
        assert job.proc is not None
        if job.proc.stdout is not None:
            for line in job.proc.stdout:
                with self._lock:
                    job.logs.append(line.rstrip("\r\n"))
        rc = job.proc.wait()
        with self._lock:
            job.returncode, job.ended_at = rc, time.time()
            if job.status == "running":
                # doctor.py uses exit code 2 for warnings; check_train_status.py and
                # check_teacher_vs_dataset_gt.py use 1 for non-passing verdict (report still written).
                if rc == 0:
                    job.status = "done"
                elif (rc == 2 and job.action_id == "doctor") or (
                    rc == 1 and job.action_id in {"check_train_status", "check_teacher_gt"}
                ):
                    job.status = "warn"
                else:
                    job.status = "failed"

    def stop(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"任务不存在: {job_id}")
            if job.status != "running" or job.proc is None:
                return job.summary()
            job.status, proc = "stopped", job.proc
        try:
            proc.terminate() if os.name == "nt" else os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError:
            pass
        return self.get(job_id, with_logs=False)

    def delete(self, job_id: str) -> dict[str, Any]:
        """Stop (if running) and remove a job/terminal entry from the console."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"任务不存在: {job_id}")
            was_running = job.status == "running" and job.proc is not None
            proc = job.proc
            if was_running:
                job.status = "stopped"
        if was_running and proc is not None:
            try:
                proc.terminate() if os.name == "nt" else os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except OSError:
                pass
        with self._lock:
            self._jobs.pop(job_id, None)
            try:
                self._order.remove(job_id)
            except ValueError:
                pass
        return {"deleted": job_id}

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].summary() for jid in reversed(self._order) if jid in self._jobs]

    def get(self, job_id: str, *, with_logs: bool = True, since: int = 0) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"任务不存在: {job_id}")
            return job.summary(with_logs=with_logs, since=since)
