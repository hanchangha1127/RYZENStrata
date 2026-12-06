"""Own the GPU draft worker and the Strata HTTP server for one Windows DMTP launch."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

from terminal.serve import winjob


CHECKPOINT_SHA = "63b3df9128975077d50b8242fa595bb0608e8fea17b44f04013b424acfbe4c6a"


def worker_python(runtime: Path) -> str:
    if explicit := os.environ.get("STRATA_DMTP_PYTHON"):
        return explicit
    record = runtime / "dmtp-python.json"
    if record.exists():
        interpreter = Path(json.loads(record.read_bytes())["python"])
        if not interpreter.is_absolute() or not interpreter.is_file():
            raise ValueError(f"Invalid ROCm Python interpreter in {record}")
        return str(interpreter)
    return sys.executable


def check_worker(proc, ipc: Path, logfile: Path) -> None:
    if (ipc / "error.txt").exists() or (ipc / "error.json").exists() or proc.poll() is not None:
        if not (ipc / "error.txt").exists():
            (ipc / "error.txt").write_text(f"DMTP worker failed. See {logfile}", encoding="utf8")
        raise RuntimeError(f"GPU DMTP worker failed (exit {proc.poll()}). See {logfile}")


def wait_worker(proc, ipc: Path, stop: Path, logfile: Path, launch_id: str, deadline: float) -> bool:
    while not stop.exists():
        check_worker(proc, ipc, logfile)
        try:
            ready = json.loads((ipc / "ready.json").read_bytes())
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"DMTP worker startup timed out. See {logfile}")
            time.sleep(0.15)
            continue
        # A Windows venv's python.exe can run the interpreter in a child of the
        # Popen PID. The per-launch token still identifies the GPU worker.
        if (ready.get("launch_id") != launch_id or not isinstance(ready.get("pid"), int) or ready["pid"] <= 0
                or ready.get("checkpoint_sha256") != CHECKPOINT_SHA
                or str(ready.get("arch", "")).split(":")[0] != "gfx1151"
                or ready.get("draft_attention") != "fused_hip"):
            raise RuntimeError(f"DMTP worker reported an unexpected checkpoint, GPU or attention implementation. See {logfile}")
        return True
    return False


def finish(proc, seconds: int) -> None:
    if proc is None:
        return
    try:
        proc.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        proc.terminate()
        proc.wait(timeout=15)


def serve(runtime: Path, cfg: dict, state: Path, active: Path, cmd: list[str], env: dict) -> int:
    ipc = state / "dmtp"
    ipc.mkdir()
    stop = state / "stop"
    worker_log = active.parent / f"dmtp-worker-{cfg['port']}.log"
    worker_cmd = [worker_python(runtime), "-u", str(runtime / "dmtp/worker.py"),
                  "--worker", str(ipc), "--model-dir", str(runtime.parent),
                  "--owner-pid", str(os.getpid())]
    cfg["env"]["STRATA_DMTP_SERVE_DIR"] = str(ipc)
    (state / "server.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf8")
    launch_id = os.urandom(16).hex()
    worker_env = {**env, "DMTP_FUSED_DRAFT": "1", "STRATA_DMTP_LAUNCH_ID": launch_id}
    worker_env.pop("PYTHONPATH", None)  # The ROCm Python owns its own torch and dependencies.
    worker_env.pop("STRATA_OWNER_ATTEST_KEY", None)

    worker = host = None
    with worker_log.open("ab") as log:
        try:
            pointer = state / "pointer"
            pointer.write_text(str(state), encoding="utf8")
            pointer.replace(active)
            worker = winjob.start_contained(worker_cmd, cwd=runtime / "dmtp", env=worker_env,
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                            creationflags=subprocess.CREATE_NO_WINDOW)
            print(f"Loading Qwen4 DMTP on GPU. Worker log: {worker_log}", flush=True)
            if not wait_worker(worker, ipc, stop, worker_log, launch_id, time.monotonic() + 300):
                return 0
            host = winjob.start_contained(cmd, cwd=cfg["cwd"], env=env, stdin=subprocess.PIPE,
                                          creationflags=subprocess.CREATE_NO_WINDOW)
            while host.poll() is None and not stop.exists():
                check_worker(worker, ipc, worker_log)
                time.sleep(0.15)
            return host.returncode or 0
        except KeyboardInterrupt:
            return 0
        finally:
            try:
                if host is not None:
                    host.stdin.close()  # Normal HTTP drain and native engine shutdown.
                    finish(host, 30)
            finally:
                try:
                    (ipc / "stop").touch()
                    finish(worker, 15)
                finally:
                    active.unlink(missing_ok=True)
