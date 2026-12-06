"""Windows launch-window lifetime checks with a local HTTP stand-in for the GPU server."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

import pytest


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows release launchers")
PROFILES = Path(__file__).resolve().parents[3] / "profiles"
WRAPPER = PROFILES / "qwen4-35b" / "strata-native" / "desktop.py"

# This process owns the socket and reports a *loading* model until the test releases it.
STAND_IN = '''\
import argparse
import ctypes
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import time

root = Path(__file__).resolve().parent
args = argparse.ArgumentParser()
args.add_argument("--port", type=int, required=True)
args.add_argument("--context", default="1m")
opt = args.parse_args()
model = json.loads((root / "server.template.json").read_text())["model_name"]
stop = root / "stop-test-owner"

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        status = "loaded" if (root / "allow-ready").exists() else "loading"
        if status == "loading":
            (root / "queried-during-load").touch()
        body = json.dumps({"data": [{"id": model, "context_length": 262144 if opt.context == "256k" else 1048576,
                                     "status": {"value": status}}]}).encode()
        self.send_response(200 if self.path == "/v1/models" else 404)
        self.end_headers()
        self.wfile.write(body)

with HTTPServer(("127.0.0.1", opt.port), Handler) as server:
    pids = (ctypes.c_ulong * 64)()
    count = ctypes.windll.kernel32.GetConsoleProcessList(pids, len(pids))
    (root / "test-owner.json").write_text(json.dumps({"pid": os.getpid(), "console_pids": list(pids[:count])}))
    server.timeout = 0.1
    deadline = time.monotonic() + 45
    while not stop.exists() and time.monotonic() < deadline:
        server.handle_request()
(root / "test-owner-stopped").touch()
'''


@pytest.fixture
def runtime(tmp_path):
    folder = tmp_path / "model folder" / "strata-native"
    folder.mkdir(parents=True)
    shutil.copyfile(WRAPPER, folder / "desktop.py")
    (folder / "server.template.json").write_text(json.dumps({"model_name": "test-mix", "context": 1048576}))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    yield folder, port
    (folder / "stop-test-owner").touch()
    if (folder / "test-owner.json").is_file():
        wait_for_file(folder / "test-owner-stopped")


def wait_for_file(path):
    deadline = time.monotonic() + 15
    while not path.is_file():
        if time.monotonic() >= deadline:
            pytest.fail(f"Timed out waiting for {path.name}")
        time.sleep(0.05)


@pytest.mark.parametrize("profile,batch", [
    ("qwen4-35b", "Start-Qwen4-Strata.bat"),
    ("qwen4-abliterated", "Start-Qwen4-Abliterated.bat"),
])
def test_launch_cmd_exits_after_load_and_server_survives(runtime, profile, batch):
    if not shutil.which("py"):
        pytest.skip("release BAT requires the Windows Python launcher")
    folder, port = runtime
    shutil.copyfile(PROFILES / profile / batch, folder.parent / batch)
    (folder / "start.py").write_text(STAND_IN, encoding="utf8")
    args = ["cmd.exe", "/d", "/c", batch, "--context", "256k", "--port", str(port)]
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    with (folder / "test-cmd.log").open("wb") as output:
        proc = subprocess.Popen(args, cwd=folder.parent, stdin=subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT,
                                startupinfo=startup, creationflags=subprocess.CREATE_NEW_CONSOLE)
        try:
            wait_for_file(folder / "queried-during-load")
            assert proc.poll() is None
            (folder / "allow-ready").touch()
            assert proc.wait(timeout=15) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
    owner = json.loads((folder / "test-owner.json").read_text())
    assert proc.pid not in owner["console_pids"]
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with client.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
        assert json.load(response)["data"][0]["status"]["value"] == "loaded"
    subprocess.run(args, cwd=folder.parent, check=True, stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   timeout=15, creationflags=subprocess.CREATE_NO_WINDOW)
    assert json.loads((folder / "test-owner.json").read_text()) == owner


def test_failed_owner_is_reported_and_logged(runtime):
    folder, port = runtime
    (folder / "start.py").write_text("raise SystemExit('synthetic startup failure')\n")
    result = subprocess.run([sys.executable, str(folder / "desktop.py"), "--port", str(port)],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode != 0
    assert "log" in (result.stdout + result.stderr).lower()
    assert any(b"synthetic startup failure" in path.read_bytes() for path in (folder / "logs").glob("*")
               if path.is_file())
