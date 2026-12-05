"""Prepare this Mix-33G's 40-layer target while leaving experts and N-grams in the input GGUF."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Qwen4-35B-A3B-abliterated-Mix-33G.gguf"
SOURCE_SHA256 = "3f21677a16d5177a5901701cd7f86680972b84541fdc41d906e1d90dd3538811"
ASSETS = ROOT / "assets"
TOOLS = ROOT / "terminal" / "tools"
sys.path.insert(0, str(TOOLS))
import iq_pack


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def run(tool: str, *args) -> None:
    subprocess.run([sys.executable, str(TOOLS / tool), *map(str, args)], check=True)


def main() -> None:
    from strata_control import winproc

    ASSETS.mkdir(exist_ok=True)
    with (ASSETS / ".prepare-target.lock").open("a+b") as lock:
        if not winproc.try_lock(lock.fileno(), exclusive=True):
            raise SystemExit("Target preparation is already running.")
        manifest = ASSETS / "target-manifest.json"
        size = SOURCE.stat().st_size
        if size != 33102024960:
            raise SystemExit(f"Unexpected Mix-33G source size: {size}")
        source_hash = digest(SOURCE)
        if source_hash != SOURCE_SHA256:
            raise SystemExit("Mix-33G differs from the verified input for this local profile.")
        if manifest.is_file():
            old = json.loads(manifest.read_text(encoding="utf8"))
            if old["source_sha256"] != source_hash:
                raise SystemExit("The GGUF differs from the file previously prepared.")
            for name, sha in old["outputs"].items():
                if not (ASSETS / name).is_file() or digest(ASSETS / name) != sha:
                    raise SystemExit("Prepared target file no longer matches its manifest: " + name)
            print("Verified existing target pack", flush=True)
            return
        original = iq_pack.Model(SOURCE)
        meta = original.files[0].metadata
        if (meta.get("general.architecture"), meta.get("qwen4exp.block_count"),
                meta.get("qwen4exp.nextn_predict_layers"), meta.get("qwen4exp.context_length")) != (
                "qwen4exp", 41, 1, 1048576):
            raise SystemExit("Unexpected target architecture, layer count or context.")
        ple = original.where["per_layer_token_embd.weight"][1]
        if ple.type_name != "IQ4_NL" or list(ple.shape) != [128, 160003584]:
            raise SystemExit("Unexpected SSD N-gram tensor layout.")
        layout = iq_pack.expert_layout(original, SOURCE)
        if isinstance(layout, str):
            raise SystemExit(layout)
        layers, table, experts, expert_bytes = layout
        if (len(layers), experts) != (40, 256):
            raise SystemExit("Unexpected routed expert geometry.")
        with tempfile.TemporaryDirectory(prefix=".mix-target-", dir=ROOT) as tmp:
            stage = Path(tmp)
            dense = stage / "trunk-dense.gguf"
            run("qwen4_split_gguf.py", "--gguf", SOURCE, "--out", dense, "--dense-only")
            pack = stage / "pack"
            pack.mkdir()
            if iq_pack.index_standalone(dense, pack, iq_pack.Model(dense), compat_bf16=True):
                raise SystemExit("Unable to prepare the dense target pack.")
            metadata = pack / "compat-bf16.json"
            record = json.loads(metadata.read_text(encoding="utf8"))
            record["source"] = "../trunk-dense.gguf"
            metadata.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
            (pack / "native_experts.txt").write_text(table, encoding="utf8")
            run("strata_tokenizer.py", "--gguf", SOURCE, "--out", pack)
            run("make_profile.py", "--no-base", "--n-layer", "40", "--n-expert", "256",
                "--out", stage / "profile.bin")
            outputs = {p.relative_to(stage).as_posix(): digest(p) for p in stage.rglob("*") if p.is_file()}
            expected = {"pack/index.txt", "pack/native_experts.txt", "pack/dense.bin",
                        "pack/tokenizer/vocab.json", "pack/tokenizer/chat_template.jinja", "profile.bin"}
            if not expected.issubset(outputs) or "pack/experts.bin" in outputs:
                raise SystemExit("Incomplete native target pack.")
            record = {"source": SOURCE.name, "source_bytes": size, "source_sha256": source_hash,
                      "trunk_layers": len(layers), "experts_per_layer": experts,
                      "source_expert_bytes": expert_bytes, "ple_bytes": ple.expected_bytes(), "outputs": outputs}
            for name, sha in outputs.items():
                dest = ASSETS / name
                if dest.exists() and (not dest.is_file() or digest(dest) != sha):
                    raise SystemExit("Existing target file differs: " + str(dest))
            for name in outputs:
                dest = ASSETS / name
                if not dest.exists():
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    (stage / name).rename(dest)
            staged_manifest = stage / manifest.name
            staged_manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
            staged_manifest.rename(manifest)
        print("Prepared target pack", manifest, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(TOOLS.parent))
    main()
