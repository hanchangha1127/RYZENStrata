"""Start the prepared Qwen4-35B-A3B HIP server from the folder beside its model shards."""
import argparse
import json
import msvcrt
import os
from pathlib import Path
import socket
import subprocess
import time
import sys
import tempfile
import urllib.request
import venv


RUNTIME = Path(__file__).resolve().parent
MODELS = RUNTIME.parent
SIZES = {"256k": 262144, "1m": 1048576}


def expand(value):
    if isinstance(value, str):
        return value.replace("@MODEL_DIR@", str(MODELS)).replace("@RUNTIME_DIR@", str(RUNTIME))
    if isinstance(value, list):
        return [expand(item) for item in value]
    if isinstance(value, dict):
        return {key: expand(item) for key, item in value.items()}
    return value


def python_for_server():
    folder = RUNTIME / ".venv"
    python = folder / "Scripts" / "python.exe"
    if not python.is_file():
        venv.create(folder, with_pip=True)
    requirements = RUNTIME / "terminal" / "requirements.txt"
    marker = folder / "installed-requirements.txt"
    pinned = requirements.read_bytes()
    if not marker.is_file() or marker.read_bytes() != pinned:
        subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(requirements)], check=True)
        marker.write_bytes(pinned)
    return python


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--context", choices=SIZES, type=str.lower, default="1m")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--stop", action="store_true", help="stop the server owned by this folder")
    args = ap.parse_args()
    if not 1 <= args.port <= 65535:
        ap.error("choose a port between 1 and 65535")
    config = expand(json.loads((RUNTIME / "server.template.json").read_text(encoding="utf-8-sig")))
    cfg_args = config["args"]
    embedded = config.get("drafting") == "mtp"
    ctx = SIZES[args.context]
    cfg_args[cfg_args.index("--max-context")+1] = str(ctx)
    config.update(port=args.port, context=ctx)
    logdir = RUNTIME / "logs"
    logdir.mkdir(exist_ok=True)
    config["log"] = str(logdir / ("engine-%d.log" % args.port))
    active = logdir / "active-run"
    if args.stop:
        try:
            run = Path(active.read_text(encoding="utf-8")).resolve()
            if run.parent != logdir.resolve() or not run.name.startswith("run-"):
                ap.error("invalid run state")
            (run / "stop").touch()
        except FileNotFoundError:
            print("No managed Qwen4 server is running.")
            return 0
        for _ in range(120):
            if not run.is_dir():
                print("Qwen4 stopped.")
                return 0
            time.sleep(0.5)
        ap.error("Qwen4 did not finish shutting down within 60 seconds")
    for flag in ("--native", "--ple-gguf"):
        path = Path(cfg_args[cfg_args.index(flag)+1])
        if not path.is_file():
            ap.error("missing model shard " + str(path))
    endpoint = "http://127.0.0.1:%d" % args.port
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            probe.bind(("127.0.0.1", args.port))
    except OSError as exc:
        if exc.winerror not in (10013, 10048):
            raise
        try:
            local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            from desktop import loaded
            if loaded(local, endpoint + "/v1", config["model_name"], ctx, config.get("drafting")):
                print("Already running:", endpoint + "/v1")
                return 0
        except (ValueError, OSError):
            pass
        ap.error("port %d is in use. Stop the existing listener or choose --port." % args.port)
    # Hold the launch lock while the GPU is loading and while the server is serving.
    with (RUNTIME / "server.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            ap.error("Qwen4 is already starting or running from this folder.")
        python = python_for_server()
        manifest = "target-manifest.json" if embedded else "artifact-sha256.json"
        if not (RUNTIME / "assets" / manifest).is_file():
            subprocess.run([str(python), str(RUNTIME / "prepare_assets.py"), "--model-dir", str(MODELS)], check=True)
        if embedded and not (RUNTIME / "mtp").is_dir():
            subprocess.run([str(python), str(RUNTIME / "prepare_mtp.py")], check=True)
        if embedded:
            for name in ("dense.txt", "dense.bin", "experts.txt", "experts.gguf.txt", "source.gguf.txt", "sha256.json"):
                if not (RUNTIME / "mtp" / name).is_file():
                    ap.error("incomplete embedded MTP pack: missing " + name)
        for flag in ("--native-dense-gguf", "--expert-profile", "--draft-model", "--mtp-draft-vocab"):
            if flag not in cfg_args:
                continue
            path = Path(cfg_args[cfg_args.index(flag)+1])
            if not path.is_file():
                ap.error("prepared file is missing: " + str(path))
        with tempfile.TemporaryDirectory(prefix="run-", dir=logdir) as state:
            path = Path(state) / "server.json"
            path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": config["cwd"], "PYTHONUTF8": "1", "STRATA_OWNER_ATTEST_KEY": os.urandom(32).hex()}
            if embedded:
                for probe in ("HC_UPMIX_CHECK", "IDX_FP16_CHECK", "SELECT_TWO_PASS_CHECK", "CVEC_FUSE_CHECK",
                              "DBG_FEAT", "DBG_ROUTE_OVERRIDE", "LOGITS_DUMP", "DUMP_FIRST_LOGITS",
                              "MTP_TOP2", "LOGPOS", "FOLLOW_LOGPOS", "SPEC_PROB"):
                    env.pop("STRATA_" + probe, None)
            cmd = [str(python), "-m", "serve.server", "--engine", "strata", "--config", str(path),
                   "--port", str(args.port), "--host", "127.0.0.1", "--parallel", "1", "--owner-fd", "0", "--shutdown-timeout", "5"]
            print(f"Qwen4-35B-A3B | GPU | Q8 KV | {'embedded MTP' if embedded else 'DFlash2'} | {ctx} tokens", flush=True)
            print("Local API:", endpoint + "/v1", "| Ctrl+C to stop.", flush=True)
            proc = subprocess.Popen(cmd, cwd=config["cwd"], stdin=subprocess.PIPE, env=env)
            pointer = Path(state) / "pointer"
            pointer.write_text(state, encoding="utf-8")
            pointer.replace(active)
            try:
                while proc.poll() is None and not (Path(state) / "stop").exists():
                    time.sleep(0.5)
            except KeyboardInterrupt:
                pass
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=60)
                finally:
                    active.unlink(missing_ok=True)
            return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
