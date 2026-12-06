"""Package the Windows desktop launcher with the original Qwen4-35B-A3B runtime."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import zipfile


PROFILE = Path(__file__).resolve().parent
BASE_SHA = "bdd69ee7e499d60952352fb4f24ce0b90abc8d2631cb0a735eec0073978996af"
LAUNCHER_FILES = ("README.md", "Start-Qwen4-Strata.bat", "strata-native/desktop.py")


def bundle(base: Path, output: Path) -> None:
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
            for member in src.infolist():
                if member.filename in LAUNCHER_FILES or member.is_dir():
                    continue
                info = zipfile.ZipInfo(member.filename)
                info.compress_type = zipfile.ZIP_DEFLATED
                with src.open(member) as reader, dest.open(info, "w") as writer:
                    shutil.copyfileobj(reader, writer, length=1 << 20)
            for name in LAUNCHER_FILES:
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_DEFLATED
                text = (PROFILE / name).read_text(encoding="utf-8")
                dest.writestr(info, text.replace("\n", "\r\n").encode("utf-8"))
        archive.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bundle(args.base_zip, args.out)
