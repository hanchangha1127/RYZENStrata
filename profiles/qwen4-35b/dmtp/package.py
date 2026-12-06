"""Package the Windows gfx1151 DMTP serving overlay on the verified standard Qwen4 MTP runtime."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


PROFILE = Path(__file__).resolve().parent
BASE_SHA = "f0e84be3a2c085341116f3ed6e8e5e90276f52da1d75fa10d8b070ff314e77e2"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bundle(base, engine, flash, out):
    if sha256(base) != BASE_SHA:
        raise ValueError("Expected the qwen4-35b-v0.2.0 Windows HIP archive")
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        tmp = Path(temp)
        result = tmp / "output.zip"
        replacements = {
            "README.md": PROFILE / "README.md",
            "strata-native/server.template.json": PROFILE / "server.template.json",
            "strata-native/dmtp_host.py": PROFILE / "dmtp_host.py",
            "strata-native/source/dmtp-terminal.patch": PROFILE / "dmtp-terminal.patch",
            "strata-native/source/ud-dmtp-serve.patch": PROFILE / "ud-dmtp-serve.patch",
        }
        for name in ("worker.py", "hip_flash.py", "shared_gguf.py", "dmtp_flash.hip"):
            replacements["strata-native/dmtp/" + name] = PROFILE / "worker" / name
        with zipfile.ZipFile(base) as src, zipfile.ZipFile(result, "w") as dest:
            for name in ("start.py", "terminal/strata_control/ryzen_policy.py", "terminal/serve/server.py",
                         "terminal/serve/server_parts/core.py"):
                path = tmp / name
                path.parent.mkdir(parents=True, exist_ok=True)
                member = "strata-native/" + name
                path.write_bytes(src.read(member).replace(b"\r\n", b"\n"))
                replacements[member] = path
            subprocess.run(["git", "init", "--quiet"], cwd=tmp, check=True)
            subprocess.run(["git", "apply", "--whitespace=nowarn", str(PROFILE / "dmtp-terminal.patch")],
                           cwd=tmp, check=True)

            def entry(name):
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_DEFLATED
                return info

            for member in src.infolist():
                if member.filename in replacements or member.filename == "strata-native/engine/strata-qwen4-mtp.exe" or member.is_dir():
                    continue
                with src.open(member) as reader, dest.open(entry(member.filename), "w") as writer:
                    shutil.copyfileobj(reader, writer, length=1 << 20)
            for name, path in replacements.items():
                data = path.read_bytes().replace(b"\r\n", b"\n")
                if not name.endswith(".patch"):
                    data = data.replace(b"\n", b"\r\n")
                dest.writestr(entry(name), data)
            for name, path in (("strata-native/engine/strata-qwen4-dmtp.exe", engine),
                               ("strata-native/dmtp/dmtp_flash.dll", flash)):
                dest.writestr(entry(name), path.read_bytes())
        result.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base-zip", "engine", "flash-dll", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    bundle(a.base_zip, a.engine, a.flash_dll, a.out)
