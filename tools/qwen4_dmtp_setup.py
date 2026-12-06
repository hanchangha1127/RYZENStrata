"""Select a Windows ROCm PyTorch interpreter for the Qwen4 DMTP worker."""
import json
import os
from pathlib import Path
import subprocess
import sys

from strata_control import acquisition, atomic

# Package discovery only. The serving worker checks the actual GPU, device and
# kernels during a user-requested start; --no-start must not initialize it here.
CHECK = ("import importlib.metadata as m; import importlib.util as u; "
         "assert '+rocm' in m.version('torch') and u.find_spec('numpy'); "
         "assert m.version('amd-torch-device-gfx1151')")


def has_worker_packages(python: Path) -> bool:
    if not python.is_file():
        return False
    try:
        return subprocess.run([str(python), "-c", CHECK], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def prepare_python(runtime: Path) -> Path:
    record = runtime / "dmtp-python.json"
    if override := os.environ.get("STRATA_DMTP_PYTHON"):
        python = Path(override).expanduser().resolve()
        if not has_worker_packages(python):
            raise ValueError("STRATA_DMTP_PYTHON must point to an interpreter with the ROCm PyTorch gfx1151 packages")
    else:
        choices = [Path(sys.executable)]
        if record.is_file():
            try:
                choices.insert(0, Path(json.loads(record.read_bytes())["python"]))
            except (ValueError, KeyError, TypeError):
                pass
        local = runtime / ".dmtp-venv" / "Scripts" / "python.exe"
        python = next((p for p in dict.fromkeys([*choices, local]) if has_worker_packages(p)), None)
        if python is None:
            acquisition.require("the Qwen4 DMTP ROCm PyTorch worker environment",
                                "py -3 tools/agent_setup.py --model qwen4-35b-a3b --drafting dmtp")
            # AMD supplies this known-good Windows wheel for 64-bit CPython 3.12.
            base = [sys.executable] if sys.version_info[:2] == (3, 12) else ["py", "-3.12"]
            if not local.is_file():
                subprocess.run([*base, "-m", "venv", str(local.parents[1])], check=True)
            subprocess.run([str(local), "-m", "pip", "install", "--index-url",
                            "https://stable.repo.amd.com/rocm/whl-next/",
                            "torch[device-gfx1151]==2.13.0+rocm10.0.0"], check=True)
            subprocess.run([str(local), "-m", "pip", "install", "numpy"], check=True)
            if not has_worker_packages(local):
                raise ValueError("The ROCm PyTorch gfx1151 packages were not installed for the worker")
            python = local
    atomic.write_text(record, json.dumps({"python": str(python.resolve())}))
    return python
