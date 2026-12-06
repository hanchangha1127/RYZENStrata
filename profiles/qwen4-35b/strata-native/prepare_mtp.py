"""Prepare the 256-expert MTP block embedded in the first verified Unsloth UD-Q4_K_M shard."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from embedded_mtp_pack import prepare


ROOT = Path(__file__).resolve().parent
TARGET = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT.parent)
    parser.add_argument("--out", type=Path, default=ROOT / "mtp")
    args = parser.parse_args()
    source = args.model_dir.resolve() / TARGET
    dest = args.out.resolve()
    if dest.exists():
        parser.error(f"MTP directory already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ud-mtp-", dir=dest.parent) as temp:
        prepared = Path(temp) / "mtp"
        prepared.mkdir()
        prepare(source, prepared)
        prepared.rename(dest)


if __name__ == "__main__":
    main()
