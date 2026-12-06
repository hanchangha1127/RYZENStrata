"""Double-click launcher for the Windows Qwen4 runtimes. Leave the server running once ready."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request


RUNTIME = Path(__file__).resolve().parent
CONTEXTS = {"256k": 262144, "1m": 1048576}


def loaded(client, url, model, context, drafting=None):
    try:
        with client.open(url + "/models", timeout=2) as response:
            entries = json.load(response)["data"]
        matches = any(item["id"] == model and item.get("context_length") == context
                      and item.get("status", {}).get("value") == "loaded" for item in entries)
        if matches and model == "qwen4-35b-a3b-ud-q4_k_m" and drafting:
            with client.open(url.removesuffix("/v1") + "/metrics", timeout=3) as response:
                return json.load(response)["engine"].get("drafting") == drafting
        return matches
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def start_owner(command, log):
    kwargs = dict(cwd=RUNTIME, stdin=subprocess.DEVNULL, stdout=log,
                  stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUTF8": "1"})
    # The Windows py launcher can put its children in a kill-on-close job.
    # Detach the lifetime owner as well as redirecting its console handles.
    try:
        return subprocess.Popen(command, creationflags=subprocess.CREATE_NO_WINDOW |
                                subprocess.CREATE_BREAKAWAY_FROM_JOB, **kwargs)
    except PermissionError as error:
        if error.winerror != 5:
            raise
        # Some hosts disallow job breakaway. A no-console child still survives a
        # normal cmd exit in a persistent parent job.
        return subprocess.Popen(command, creationflags=subprocess.CREATE_NO_WINDOW, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", choices=CONTEXTS, type=str.lower, default="1m")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("choose a port between 1 and 65535")
    command = [sys.executable, "-u", str(RUNTIME / "start.py"), "--port", str(args.port),
               "--context", args.context]
    if args.stop:
        return subprocess.call(command + ["--stop"], cwd=RUNTIME)
    config = json.loads((RUNTIME / "server.template.json").read_text(encoding="utf-8-sig"))
    model = config["model_name"]
    url = f"http://127.0.0.1:{args.port}/v1"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if loaded(client, url, model, CONTEXTS[args.context], config.get("drafting")):
        print("Already running:", url)
        return 0

    logs = RUNTIME / "logs"
    logs.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=logs, prefix="desktop-", suffix=".log", delete=False) as log:
        print(f"Loading {model}. This window will close when ready.\nLog: {log.name}", flush=True)
        owner = start_owner(command, log)
    started = time.monotonic()
    next_notice = started + 15
    while True:
        status = owner.poll()
        if status not in (None, 0):
            with open(log.name, "rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 4096))
                print(stream.read().decode("utf-8", errors="replace").strip(), file=sys.stderr)
            raise SystemExit(f"Startup failed (exit {status}). See {log.name}")
        if loaded(client, url, model, CONTEXTS[args.context], config.get("drafting")):
            print(f"Ready: {url}", flush=True)
            return 0
        if status == 0:
            raise SystemExit(f"Launcher exited before the requested model was ready. See {log.name}")
        now = time.monotonic()
        if now >= next_notice:
            print(f"Still loading ({now - started:.0f} s)...", flush=True)
            next_notice = now + 15
        time.sleep(0.5)


if __name__ == "__main__":
    raise SystemExit(main())
