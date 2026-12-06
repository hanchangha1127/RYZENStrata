"""Build the Mix-33G Windows ZIP from the pinned Qwen4 runtime and rebuilt HIP executable."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile
import zipfile


PROFILE = Path(__file__).resolve().parent
BASE_SHA = "bdd69ee7e499d60952352fb4f24ce0b90abc8d2631cb0a735eec0073978996af"
TERMINAL_PATCH = PROFILE / "strata-native/source/mix-terminal.patch"
PATCHED = ("terminal/strata_control/ryzen_policy.py", "terminal/serve/server_parts/engines.py")
PROFILE_FILES = (
    "README.md", "Start-Qwen4-Abliterated.bat", "Stop-Qwen4-Abliterated.bat",
    "strata-native/start.py", "strata-native/server.template.json", "strata-native/prepare-target.py",
    "strata-native/prepare_mtp.py", "strata-native/source/mix-embedded-mtp.patch",
    "strata-native/source/mix-terminal.patch", "strata-native/source/README.md",
)


def bundle(base: Path, engine: Path, output: Path) -> None:
    with base.open("rb") as original:
        sha = hashlib.sha256()
        for block in iter(lambda: original.read(1 << 20), b""):
            sha.update(block)
    if sha.hexdigest() != BASE_SHA:
        raise ValueError("Expected the qwen4-35b-v0.1.0 Windows runtime ZIP")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        archive = work / "package.zip"
        with zipfile.ZipFile(base) as src, zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as dest:
            def add(name, data):
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_DEFLATED
                dest.writestr(info, data)

            for member in src.infolist():
                name = member.filename
                runtime_file = name.removeprefix("strata-native/")
                if runtime_file in PATCHED:
                    path = work / runtime_file
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(src.read(member).replace(b"\r\n", b"\n"))
                elif not member.is_dir() and (
                    runtime_file == "LICENSE" or runtime_file == "source/qwen4-native.patch"
                    or runtime_file.startswith("engine/") and runtime_file != "engine/strata.exe"
                    or runtime_file.startswith("terminal/") and not runtime_file.startswith("terminal/data/draft_vocab")
                ):
                    add(name, src.read(member))
            subprocess.run(["git", "init", "--quiet"], cwd=work, check=True)
            subprocess.run(["git", "apply", "--whitespace=nowarn", str(TERMINAL_PATCH)], cwd=work, check=True)
            for path in PATCHED:
                add("strata-native/" + path, (work / path).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            for name in PROFILE_FILES:
                data = (PROFILE / name).read_bytes().replace(b"\r\n", b"\n")
                if not name.endswith(".patch"):
                    data = data.replace(b"\n", b"\r\n")
                add(name, data)
            desktop = (PROFILE.parent / "qwen4-35b/strata-native/desktop.py").read_text(encoding="utf-8")
            add("strata-native/desktop.py", desktop.replace("\n", "\r\n").encode("utf-8"))
            add("strata-native/engine/strata-mix-mtp.exe", engine.read_bytes())
        # The release archive contains only the listed profile and upstream runtime files.
        if output.exists():
            raise FileExistsError(output)
        archive.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-zip", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bundle(args.base_zip, args.engine, args.out)
