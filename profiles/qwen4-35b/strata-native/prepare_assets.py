"""Prepare or verify the 40-layer UD-Q4_K_M target from its two original GGUF shards."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "terminal" / "tools"
sys.path.insert(0, str(TOOLS))
TARGET = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ENGRAM = "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
SOURCES = {
    TARGET: (23664328800, "e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76"),
    ENGRAM: (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
}
TARGET_FILES = (
    "trunk-dense.gguf", "profile.bin", "pack/compat-bf16.json", "pack/conversions.json",
    "pack/dense.bin", "pack/index.txt", "pack/native_experts.txt", "pack/tokenizer/chat_template.jinja",
    "pack/tokenizer/merges.txt", "pack/tokenizer/token_type.json", "pack/tokenizer/tokenizer.json",
    "pack/tokenizer/vocab.json",
)
# SHA-256 of the canonical JSON of the twelve target-file digests in the previous Windows release.
# A legacy manifest did not identify its input model. Check its target output identity before reuse.
LEGACY_TARGET_DIGEST = "173915127b22bd886083af6583414763936a92fd9233bc01c4ea4616ef08020c"
MANIFEST = "target-manifest.json"


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def target_manifest(directory):
    return {
        "sources": {name: sha for name, (_, sha) in SOURCES.items()},
        "outputs": {name: digest(directory / name) for name in TARGET_FILES},
    }


def prepare(models, out):
    import iq_pack

    source = models / TARGET
    dense = out / "trunk-dense.gguf"
    subprocess.run([sys.executable, TOOLS / "qwen4_split_gguf.py", "--gguf", source,
                    "--dense-only", "--out", dense], check=True)
    pack = out / "pack"
    pack.mkdir()
    if iq_pack.index_standalone(dense, pack, iq_pack.Model(dense), compat_bf16=True):
        raise ValueError("Failed to pack the target dense tensors")
    conversion = pack / "compat-bf16.json"
    meta = json.loads(conversion.read_text(encoding="utf8"))
    meta["source"] = "../trunk-dense.gguf"
    conversion.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    layout = iq_pack.expert_layout(iq_pack.Model(source), source)
    if isinstance(layout, str):
        raise ValueError(layout)
    layers, table, experts, _ = layout
    if len(layers) != 40 or experts != 256:
        raise ValueError("Expected 40 target layers and 256 routed experts per layer")
    (pack / "native_experts.txt").write_text(table, encoding="utf8")
    subprocess.run([sys.executable, TOOLS / "strata_tokenizer.py", "--gguf", source, "--out", pack], check=True)
    subprocess.run([sys.executable, TOOLS / "make_profile.py", "--no-base", "--n-layer", "40", "--n-expert", "256",
                    "--out", out / "profile.bin"], check=True)


def verify_existing(out):
    current = target_manifest(out)
    manifest = out / MANIFEST
    if manifest.is_file():
        if json.loads(manifest.read_text(encoding="utf8")) != current:
            raise ValueError(f"Target files differ from {manifest}. Choose a new --out directory to rebuild.")
        print("Verified existing target pack:", out, flush=True)
        return

    legacy = out / "artifact-sha256.json"
    if not legacy.is_file():
        raise ValueError(f"Existing target directory lacks a preparation manifest: {out}")
    previous = json.loads(legacy.read_text(encoding="utf8"))
    outputs = current["outputs"]
    fingerprint = hashlib.sha256(json.dumps(outputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if fingerprint != LEGACY_TARGET_DIGEST or any(previous.get(k) != v for k, v in outputs.items()):
        raise ValueError(f"Existing files do not match the published UD-Q4_K_M target: {out}")
    # Write only the target receipt. The caller controls removal of obsolete external draft files.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        receipt = Path(tmp) / MANIFEST
        receipt.write_text(json.dumps(current, indent=2) + "\n", encoding="utf8")
        receipt.replace(manifest)
    print("Verified and reused the existing UD-Q4_K_M target pack:", out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT.parent)
    parser.add_argument("--out", type=Path, default=ROOT / "assets")
    args = parser.parse_args()
    models, out = args.model_dir.resolve(), args.out.resolve()
    for name, (size, sha) in SOURCES.items():
        path = models / name
        print("Verifying", name, flush=True)
        if not path.is_file() or path.stat().st_size != size or digest(path) != sha:
            parser.error(f"Missing or incorrect source GGUF: {path}")
    if out.exists():
        verify_existing(out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".ud-target-") as temp:
        prepared = Path(temp) / "assets"
        prepared.mkdir()
        prepare(models, prepared)
        (prepared / MANIFEST).write_text(json.dumps(target_manifest(prepared), indent=2) + "\n", encoding="utf8")
        prepared.rename(out)
    print("Prepared target pack:", out, flush=True)


if __name__ == "__main__":
    main()
