"""Windows process ownership for the DMTP profile, using tiny standalone child processes."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows Qwen4 runtime")
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def supervisor(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    path = ROOT / "profiles/qwen4-35b/dmtp/dmtp_host.py"
    spec = importlib.util.spec_from_file_location("qwen4_dmtp_host", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("STRATA_DMTP_PYTHON", sys.executable)
    return module


def wait_file(path, job):
    deadline = time.monotonic() + 10
    while not path.is_file():
        if job.done():
            job.result()
            pytest.fail(f"Supervisor exited before {path}")
        if time.monotonic() >= deadline:
            pytest.fail(f"Timeout waiting for {path}")
        time.sleep(.02)


@pytest.mark.parametrize("crash", [False, True])
def test_worker_and_http_host_share_one_lifetime(supervisor, tmp_path, crash):
    runtime = tmp_path / "model folder" / "strata-native"
    state = runtime / "logs/run-test"
    worker_dir = runtime / "dmtp"
    state.mkdir(parents=True)
    worker_dir.mkdir()
    worker = worker_dir / "worker.py"
    worker.write_text('''import argparse, json, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--worker", type=Path)
p.add_argument("--model-dir")
p.add_argument("--owner-pid", type=int)
a = p.parse_args()
assert a.owner_pid == int(os.environ["TEST_DMTP_OWNER"])
ipc = a.worker
tmp = ipc / "ready.tmp"
tmp.write_text(json.dumps({"pid": os.getpid(), "launch_id": os.environ["STRATA_DMTP_LAUNCH_ID"],
                           "arch": "gfx1151", "draft_attention": "fused_hip",
                           "checkpoint_sha256": %r}))
tmp.replace(ipc / "ready.json")
while not (ipc / "stop").is_file():
    if (ipc / "simulate-crash").is_file():
        sys.exit(17)
    time.sleep(.02)
(ipc / "worker-stopped").touch()
''' % supervisor.CHECKPOINT_SHA)
    host = runtime / "fake_host.py"
    host.write_text('''import json, sys
from pathlib import Path
s = Path(sys.argv[1])
ipc = Path(json.loads((s / "server.json").read_bytes())["env"]["STRATA_DMTP_SERVE_DIR"])
assert (ipc / "ready.json").is_file()
(s / "host-ready").touch()
sys.stdin.buffer.read()
(s / "host-stopped").touch()
''')
    cfg = {"env": {}, "port": 8080, "cwd": str(runtime)}
    active = state.parent / "active-run"
    with ThreadPoolExecutor(max_workers=1) as pool:
        run = pool.submit(supervisor.serve, runtime, cfg, state, active,
                          [sys.executable, str(host), str(state)],
                          {**os.environ, "TEST_DMTP_OWNER": str(os.getpid())})
        try:
            wait_file(state / "host-ready", run)
            assert Path(active.read_text()) == state
            if crash:
                (state / "dmtp/simulate-crash").touch()
                with pytest.raises(RuntimeError, match="DMTP worker failed"):
                    run.result(timeout=10)
                assert (state / "dmtp/error.txt").is_file()
            else:
                (state / "stop").touch()
                assert run.result(timeout=10) == 0
                assert (state / "dmtp/worker-stopped").is_file()
        finally:
            (state / "stop").touch()
    assert (state / "host-stopped").is_file()
    assert not active.exists()
