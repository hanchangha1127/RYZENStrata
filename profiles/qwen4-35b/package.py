"""Build a Windows Qwen4-35B-A3B release using the pinned base HIP runtime."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


PROFILE = Path(__file__).resolve().parent
BASE_SHA = "bdd69ee7e499d60952352fb4f24ce0b90abc8d2631cb0a735eec0073978996af"
LAUNCHER_FILES = ("README.md", "Start-Qwen4-Strata.bat", "strata-native/desktop.py")


def bundle(base: Path, output: Path, mtp_engine: Path | None = None) -> None:
    if output.exists():
        raise FileExistsError(output)
    digest = hashlib.sha256()
    with base.open("rb") as original:
        for block in iter(lambda: original.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != BASE_SHA:
        raise ValueError("Expected the qwen4-35b-v0.1.0 Windows runtime ZIP")

    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        archive = Path(temp) / "package.zip"
        with zipfile.ZipFile(base) as src, zipfile.ZipFile(archive, "w") as dest:
            replacements = {name: PROFILE / name for name in LAUNCHER_FILES}
            if mtp_engine is not None:
                mix = PROFILE.parent / "qwen4-abliterated" / "strata-native"
                regular = PROFILE / "strata-native"
                variant = PROFILE / "mtp"
                # Apply the MTP policy to the exact Terminal sources in this base ZIP.
                policy = Path(temp) / "terminal" / "strata_control" / "ryzen_policy.py"
                policy.parent.mkdir(parents=True)
                policy_member = "strata-native/terminal/strata_control/ryzen_policy.py"
                policy.write_bytes(src.read(policy_member).replace(b"\r\n", b"\n"))
                subprocess.run(["git", "init", "--quiet"], cwd=temp, check=True)
                subprocess.run(["git", "apply", "--whitespace=nowarn", str(variant / "mtp-terminal.patch")],
                               cwd=temp, check=True)
                replacements.update({
                    "README.md": variant / "README.md",
                    "strata-native/server.template.json": variant / "server.template.json",
                    "strata-native/start.py": regular / "start.py",
                    "strata-native/prepare_assets.py": regular / "prepare_assets.py",
                    "strata-native/prepare_mtp.py": regular / "prepare_mtp.py",
                    "strata-native/embedded_mtp_pack.py": mix / "prepare_mtp.py",
                    "strata-native/source/mtp-terminal.patch": variant / "mtp-terminal.patch",
                    "strata-native/source/mix-embedded-mtp.patch": mix / "source" / "mix-embedded-mtp.patch",
                    "strata-native/source/ud-embedded-mtp.patch": regular / "source" / "ud-embedded-mtp.patch",
                    policy_member: policy,
                })
            for member in src.infolist():
                if member.filename in replacements or member.is_dir():
                    continue
                if mtp_engine is not None and (member.filename == "strata-native/engine/strata.exe" or
                                               member.filename.startswith("strata-native/terminal/data/draft_vocab")):
                    continue
                info = zipfile.ZipInfo(member.filename)
                info.compress_type = zipfile.ZIP_DEFLATED
                with src.open(member) as reader, dest.open(info, "w") as writer:
                    shutil.copyfileobj(reader, writer, length=1 << 20)
            for name, path in replacements.items():
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_DEFLATED
                text = path.read_text(encoding="utf-8")
                if not name.endswith(".patch"):
                    text = text.replace("\n", "\r\n")
                dest.writestr(info, text.encode("utf-8"))
            if mtp_engine is not None:
                info = zipfile.ZipInfo("strata-native/engine/strata-qwen4-mtp.exe")
                info.compress_type = zipfile.ZIP_DEFLATED
                with mtp_engine.open("rb") as reader, dest.open(info, "w") as writer:
                    shutil.copyfileobj(reader, writer, length=1 << 20)
        archive.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mtp-engine", type=Path, help="package the embedded MTP variant with this rebuilt engine")
    args = parser.parse_args()
    bundle(args.base_zip, args.out, args.mtp_engine)
