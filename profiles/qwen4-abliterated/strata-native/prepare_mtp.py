"""Build the HIP draft runtime from the block embedded in OrcaRouter's local Mix-33G GGUF."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "terminal" / "tools"))
import iq_pack
import mtp_rt

TARGET = "Qwen4-35B-A3B-abliterated-Mix-33G.gguf"
PREFIX = "blk.40."


def prepare(source, out):
    model = iq_pack.Model(source)
    md = model.files[0].metadata
    if (md.get("general.architecture"), md.get("qwen4exp.block_count"), md.get("qwen4exp.nextn_predict_layers"),
        md.get("qwen4exp.embedding_length"), md.get("qwen4exp.expert_count")) != ("qwen4exp", 41, 1, 2048, 256):
        raise ValueError("Expected a 40-layer Qwen4 target with one embedded MTP layer.")
    def tensor(name, shape):
        key = PREFIX + name
        info = model.where[key][1]
        if list(info.shape) != list(shape):
            raise ValueError(f"{key}: expected {shape}, found {info.shape}")
        return model.bytes(key), info.type_name

    def values(name, shape):
        raw, kind = tensor(name, shape)
        return iq_pack.dequantize(raw, kind).reshape(shape[::-1])

    specs = [
        ("nextn.enorm.weight", (2048,), "pre_fc_norm_embedding.weight", "f32"),
        ("nextn.hnorm.weight", (8192,), "pre_fc_norm_hidden.weight", "f32"),
        ("attn_q_norm.weight", (256,), "self_attn.q_norm.weight", "f32"),
        ("attn_k_norm.weight", (256,), "self_attn.k_norm.weight", "f32"),
        ("attn_q.weight", (2048,8192), "self_attn.q_proj.weight", "q8_0"),
        ("attn_k.weight", (2048,512), "self_attn.k_proj.weight", "q8_0"),
        ("attn_v.weight", (2048,512), "self_attn.v_proj.weight", "q8_0"),
        ("attn_output.weight", (4096,2048), "self_attn.o_proj.weight", "q8_0"),
        ("ffn_gate_shexp.weight", (2048,512), "mlp.shared_expert.gate_proj.weight", "q8_0"),
        ("ffn_up_shexp.weight", (2048,512), "mlp.shared_expert.up_proj.weight", "q8_0"),
        ("ffn_down_shexp.weight", (512,2048), "mlp.shared_expert.down_proj.weight", "q8_0"),
        ("ffn_gate_inp.weight", (2048,256), "mlp.gate.weight", "bf16"),
        ("ffn_gate_inp_shexp.weight", (2048,), "mlp.shared_expert_gate.weight", "bf16"),
    ]
    for layer, prefix in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection"),
                          ("nextn.hc_head", "hyper_connection_mixer")):
        specs.extend([
            (layer + "_norm.weight", (8192,), prefix+".hc_norm.weight", "f32"),
            (layer + "_up.weight", (256,8192), prefix+".input_mix_weight_up.weight", "bf16"),
        ])
    specs.append(("nextn.hc_head_down.weight", (8192,256), "hyper_connection_mixer.input_mix_weight_down.weight", "bf16"))
    index = []
    with (out / "dense.bin").open("xb") as dense:
        def write_part(name, fmt, matrix):
            if not np.isfinite(matrix).all():
                raise ValueError("Nonfinite weights in " + name)
            data = np.ascontiguousarray(matrix, dtype=np.float32)
            rows, cols = data.shape if data.ndim == 2 else (1, data.size)
            if fmt == "q8_0":
                raw = mtp_rt.q8_0(data)
            elif fmt == "bf16":
                bits = data.view(np.uint32)
                raw = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()
            else:
                # GGUF norm weights already contain the effective RMSNorm multipliers.
                raw = data.astype("<f4", copy=False).tobytes()
            dense.write(bytes((-dense.tell()) % 256))
            off = dense.tell()
            dense.write(raw)
            index.append(f"{name} {fmt} {rows} {cols} {off} {len(raw)}")
        for source_name, shape, dest_name, fmt in specs:
            write_part(dest_name, fmt, values(source_name, shape))
        fc = values("nextn.eh_proj.weight", (4096, 2048))
        write_part("fc_embedding.weight", "q8_0", fc[:, :2048])
        write_part("fc_hidden.weight", "q8_0", fc[:, 2048:])
        for layer, name in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
            both = values(layer + "_down_inject.weight", (8192,260))
            write_part(name + ".input_mix_weight_down.weight", "bf16", both[:256])
            write_part(name + ".block_inject_weight.weight", "bf16", both[256:])
    (out / "dense.txt").write_text("\n".join(index)+"\n", encoding="ascii")

    roles = []
    for name, shape in (("gate", (2048,512,256)), ("up", (2048,512,256)), ("down", (512,2048,256))):
        key = PREFIX + "ffn_" + name + "_exps.weight"
        file, info, _, path = model.where[key]
        if info.type_name != "Q5_K" or list(info.shape) != list(shape) or path != source:
            raise ValueError("Unexpected embedded Q5_K tensor: " + key)
        per_expert = info.expected_bytes() // 256
        roles.append((key, file.data_start + info.offset, per_expert))
    size = sum(per_expert for _, _, per_expert in roles)
    lines = [f"{key} {offset} {per_expert}" for key, offset, per_expert in roles]
    (out / "experts.gguf.txt").write_text("strata-embedded-mtp-v1 256\n" + "\n".join(lines) + "\n", encoding="ascii")
    (out / "experts.txt").write_text(
        f"format native\ngu_type 13\nd_type 13\nn_expert 256\nn_embd 2048\nn_ff 512\nblob_bytes {size}\n", encoding="ascii")
    (out / "source.gguf.txt").write_text(source.name+"\n", encoding="ascii")
    files = {}
    for path in sorted(out.iterdir()):
        digest = sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 << 20), b""):
                digest.update(block)
        files[path.name] = digest.hexdigest()
    (out / "sha256.json").write_text(json.dumps(files, indent=2)+"\n", encoding="ascii")
    print(f"Embedded MTP layer 40: {len(index)} projections and norms, 256 Q5_K routed experts.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "mtp")
    dest = parser.parse_args().out.resolve()
    if dest.exists():
        raise SystemExit("MTP directory already exists: " + str(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mix-mtp-", dir=dest.parent) as temp:
        new = Path(temp) / "mtp"
        new.mkdir()
        prepare(HERE.parent / TARGET, new)
        new.rename(dest)
