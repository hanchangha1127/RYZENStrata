"""Persistent gfx1151 DMTP continuation worker for the Qwen4-35B-A3B UD target."""
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
import time
import traceback

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from shared_gguf import SharedGGUF


ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda", 0)  # PyTorch exposes ROCm devices through its CUDA API.
BF16 = torch.bfloat16
CHECKPOINT_SHA = "63b3df9128975077d50b8242fa595bb0608e8fea17b44f04013b424acfbe4c6a"
CONFIG_SHA = "2c94bf59925f95942182737c0875e79b4a50ddf47cdbf02ad842a7db7e57eaaa"
MAX_CONTEXT = 1048576
MAX_TRANSFER = 512
HIDDEN = 2048
VOCAB = 248320
MASK = 248280


class GPUOnly(TorchDispatchMode):
    """Reject model operations involving a host tensor, including intermediate results."""
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        for x in tree_leaves((args, kwargs)):
            if isinstance(x, torch.Tensor) and x.device != DEVICE:
                raise RuntimeError(f"Non-HIP model input for {func}")
        out = func(*args, **kwargs)
        for x in tree_leaves(out):
            if isinstance(x, torch.Tensor) and x.device != DEVICE:
                raise RuntimeError(f"Non-HIP model output for {func}")
        return out


def check_digest(path, expected):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def load_weights(path):
    weights = {}
    with path.open("rb") as f:
        header_len, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
            for key, row in header.items():
                if key == "__metadata__":
                    continue
                start, end = row["data_offsets"]
                count = math.prod(row["shape"])
                if row["dtype"] != "BF16" or end - start != 2 * count:
                    raise ValueError(f"Unexpected checkpoint tensor {key}")
                # No host weight conversion; preserve the checkpoint's BF16 storage.
                view = torch.frombuffer(mapping, dtype=BF16, count=count, offset=8 + header_len + start)
                weights[key] = view.reshape(row["shape"]).to(DEVICE)
                del view
    return weights


def rms(x, weight, *, centered=True):
    xf = x.float()
    gamma = weight.float() + 1 if centered else weight.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) * gamma).to(BF16)


def rope(x, cos, sin):
    # Text assigns the same position to all three MRoPE sections; the leading 64 channels rotate.
    left, right = x[:, :, :32].float(), x[:, :, 32:64].float()
    return torch.cat(((left * cos - right * sin).to(BF16),
                      (right * cos + left * sin).to(BF16), x[:, :, 64:]), dim=-1)


def hc_mix(x, weights, prefix, inject=True):
    norm = rms(x, weights[prefix + ".hc_norm.weight"].reshape(4, HIDDEN))
    flat = norm.flatten(1)
    down = F.silu(F.linear(flat, weights[prefix + ".input_mix_weight_down.weight"]) / 4)
    gate = F.linear(down, weights[prefix + ".input_mix_weight_up.weight"]).sigmoid().reshape(x.shape)
    mixed = (gate * norm).mean(dim=1)
    if not inject:
        return mixed, None
    injection = 2 * (F.linear(flat, weights[prefix + ".block_inject_weight.weight"]) / 4).sigmoid()
    return mixed, injection.unsqueeze(-1)


def grouped_conv(x, base, delta):
    grouped = x.reshape(8, 128, 16)
    shifted = torch.cat((torch.zeros_like(grouped[:1]), grouped[:-1]), dim=0)
    coeff = base.reshape(1, 2, 128, 16) + delta.unsqueeze(-1)
    return (grouped * coeff[:, 0] + shifted * coeff[:, 1]).reshape(8, HIDDEN)


def conv_input(x, weights, prefix):
    coeff = F.linear(x, weights[prefix + ".kernel_projection.weight"]).reshape(8, 2, 2, 128)
    base = weights[prefix + ".base_kernel"]
    return grouped_conv(x, base[0], coeff[:, 0]), (base[1], coeff[:, 1])


class KV:
    """Committed prefix K/V plus eight temporary slots for the bidirectional draft block."""
    def __init__(self, limit):
        self.limit = limit
        self.capacity = 0
        self.k = self.v = None

    def ensure(self, required, used):
        need = min(required, self.limit)
        if self.capacity >= max(need, 1):
            return
        size = min(self.limit, max(256, need, self.capacity * 2))
        # Grow one buffer at a time. Retain only current-epoch committed rows.
        def grow(old):
            new = torch.empty((size + 8, 2, 256), dtype=BF16, device=DEVICE)
            if used:
                new[:used].copy_(old[:used])
            return new
        self.k = grow(self.k)
        self.v = grow(self.v)
        self.capacity = size

    def append(self, k, v, start):
        n = len(k)
        self.ensure(start + n, min(start, self.limit))
        first = start % self.limit
        contiguous = min(n, self.limit - first)
        self.k[first:first + contiguous].copy_(k[:contiguous])
        self.v[first:first + contiguous].copy_(v[:contiguous])
        if contiguous < n:
            self.k[:n - contiguous].copy_(k[contiguous:])
            self.v[:n - contiguous].copy_(v[contiguous:])

    def with_block(self, k, v, start):
        n = min(start, self.limit)
        self.ensure(start, n)
        self.k[n:n + 8].copy_(k)
        self.v[n:n + 8].copy_(v)
        # After the sliding ring wraps the prefix is cyclically ordered. K already contains
        # absolute rotary positions, and every query attends to the same set of prefix rows.
        return self.k[:n + 8], self.v[:n + 8]


class Draft:
    def __init__(self, model_dir, checkpoint):
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("DMTP requires a ROCm-enabled PyTorch installation")
        self.arch = torch.cuda.get_device_properties(DEVICE).gcnArchName.split(":")[0]
        if self.arch != "gfx1151":
            raise RuntimeError(f"DMTP requires gfx1151, found {self.arch}")
        from hip_flash import attention
        self.attention = attention
        check_digest(checkpoint, CHECKPOINT_SHA)
        check_digest(ROOT / "config.json", CONFIG_SHA)
        self.weights = load_weights(checkpoint)
        self.shared = SharedGGUF(model_dir, DEVICE)
        self.frequency = torch.pow(10000000., -torch.arange(0, 64, 2, device=DEVICE, dtype=torch.float32) / 64)
        self.caches = [KV(2048) for _ in range(4)] + [KV(MAX_CONTEXT)]
        self.length = 0

    def positions(self, start, count):
        pos = torch.arange(start, start + count, device=DEVICE, dtype=torch.float32)
        phase = pos[:, None] * self.frequency
        return phase.cos().unsqueeze(1), phase.sin().unsqueeze(1)

    def kv(self, prefix, x, angles):
        w = self.weights
        key = F.linear(x, w[prefix + ".k_proj.weight"]).reshape(-1, 2, 256)
        value = F.linear(x, w[prefix + ".v_proj.weight"]).reshape(-1, 2, 256)
        return rope(rms(key, w[prefix + ".k_norm.weight"]), *angles), value

    def append(self, features):
        n = len(features)
        if not 0 < n <= MAX_TRANSFER or self.length + n > MAX_CONTEXT:
            raise ValueError("Target feature chunk exceeds the Qwen4 context or transfer size")
        w = self.weights
        angles = self.positions(self.length, n)
        ctx = rms(F.linear(features.reshape(n, 5 * HIDDEN).to(BF16), w["fc.weight"]), w["hidden_norm.weight"])
        for i, cache in enumerate(self.caches):
            k, v = self.kv(f"layers.{i}.self_attn", ctx, angles)
            cache.append(k, v, self.length)
        self.length += n

    def propose(self, hidden, ids):
        if self.length + 8 > MAX_CONTEXT:
            raise ValueError("DMTP proposal extends past the target context")
        w = self.weights
        token_embedding = self.shared.embedding(ids)
        mtp = rms(hidden.to(BF16), w["mtp_prefix_conditioner.norm.weight"], centered=False)
        low = F.linear(mtp, w["mtp_prefix_conditioner.down_proj.weight"])
        token_embedding[1] += F.linear(low, w["mtp_prefix_conditioner.proj.weight"])
        x = token_embedding.unsqueeze(1).repeat(1, 4, 1)
        angles = self.positions(self.length, 8)
        for i, cache in enumerate(self.caches):
            layer = f"layers.{i}"
            attn = layer + ".self_attn"
            mixed, injection = hc_mix(x, w, layer + ".attn_hc")
            h, coeff = conv_input(mixed, w, layer + ".attention_conv")
            q = F.linear(h, w[attn + ".q_proj.weight"]).reshape(8, 16, 256)
            q = rope(rms(q, w[attn + ".q_norm.weight"]), *angles)
            k, v = self.kv(attn, h, angles)
            k, v = cache.with_block(k, v, self.length)
            out = self.attention(q, k, v).reshape(8, 4096)
            out = out * F.linear(h, w[attn + ".output_gate_proj.weight"]).sigmoid()
            out = grouped_conv(F.linear(out, w[attn + ".o_proj.weight"]), *coeff)
            x = x + out.unsqueeze(1) * injection
            mixed, injection = hc_mix(x, w, layer + ".mlp_hc")
            h, coeff = conv_input(mixed, w, layer + ".mlp_conv")
            mlp = layer + ".mlp"
            gated = F.silu(F.linear(h, w[mlp + ".gate_proj.weight"])) * F.linear(h, w[mlp + ".up_proj.weight"])
            out = grouped_conv(F.linear(gated, w[mlp + ".down_proj.weight"]), *coeff).clamp(-1000, 1000)
            x = x + out.unsqueeze(1) * injection
        h, _ = hc_mix(x, w, "hc_mixer", inject=False)
        scored = h[1:7].contiguous()
        logits = self.shared.logits(scored)
        torch._assert_async(torch.isfinite(logits).all(), "Nonfinite DMTP draft logits")
        unary, candidates = logits.topk(16, dim=-1, sorted=True)
        z = F.linear(scored, w["candidate_selector.hidden_projection.weight"])
        pred = w["candidate_selector.predecessor_codebook"]
        succ = w["candidate_selector.successor_codebook"]
        token = ids[1:2]
        path = []
        for i in range(6):
            previous = pred.index_select(0, token) * z[i]
            score = (succ.index_select(0, candidates[i]).float() @ previous.float().T).squeeze(-1)
            token = candidates[i].index_select(0, (unary[i] + score).argmax().reshape(1))
            path.append(token)
        return torch.cat(path)


def receive_float(path, shape):
    size = math.prod(shape) * 4
    if path.stat().st_size != size:
        raise ValueError(f"Incomplete native feature file: {path.name}")
    data = bytearray(size)
    with path.open("rb") as stream:
        if stream.readinto(data) != size:
            raise ValueError(f"Short read from native feature file: {path.name}")
    return torch.frombuffer(data, dtype=torch.float32).reshape(shape).to(DEVICE)


def publish(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def parent_handle(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    return kernel, handle


def serve(folder, model_dir, checkpoint, owner_pid):
    folder.mkdir(parents=True, exist_ok=True)
    request = folder / "request.txt"
    reply = folder / "reply.txt"
    ready = folder / "ready.json"
    if any((folder / file).exists() for file in ("ready.json", "request.txt", "reply.txt", "error.txt", "stop")):
        raise ValueError("A new, private DMTP IPC directory is required for each server instance")
    kernel = handle = None
    try:
        if owner_pid is not None:
            kernel, handle = parent_handle(owner_pid)
        with torch.inference_mode():
            model = Draft(model_dir, checkpoint)
            # Warm HIP kernels before reporting ready; no synthetic KV is committed to a real request.
            with GPUOnly():
                model.append(torch.ones((1, 5, HIDDEN), dtype=torch.float32, device=DEVICE))
                model.propose(torch.ones(HIDDEN, device=DEVICE),
                              torch.tensor([16, 11] + [MASK] * 6, dtype=torch.int64, device=DEVICE))
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            model.length = 0
            publish(ready, json.dumps({"pid": os.getpid(), "launch_id": os.environ.get("STRATA_DMTP_LAUNCH_ID", ""),
                                       "device": torch.cuda.get_device_name(DEVICE),
                                       "arch": model.arch, "checkpoint_sha256": CHECKPOINT_SHA,
                                       "draft_attention": "fused_hip", "draft_kv_dtype": "bfloat16"}))
            last_serial = epoch = None
            while not (folder / "stop").exists():
                if handle is not None and kernel.WaitForSingleObject(handle, 0) != 258:  # WAIT_TIMEOUT
                    break
                if not request.exists():
                    time.sleep(.002)
                    continue
                serial, current, end, anchor, t1 = map(int, request.read_text(encoding="ascii").split())
                request.unlink()
                if reply.exists() or serial < 0 or current < 0 or (last_serial is not None and serial <= last_serial):
                    raise ValueError("Out-of-order DMTP request")
                if epoch != current:
                    model.length = 0
                count = end - model.length
                if not 0 <= count <= MAX_TRANSFER or end > MAX_CONTEXT:
                    raise ValueError(f"Invalid DMTP feature interval {model.length}..{end}")
                if count:
                    rows = receive_float(folder / "features.f32", (count, 5, HIDDEN))
                    with GPUOnly():
                        model.append(rows)
                append_only = (anchor, t1) == (-1, -1)
                if append_only:
                    torch.cuda.synchronize()
                    answer = "OK"
                else:
                    if not (0 <= anchor < VOCAB and 0 <= t1 < VOCAB):
                        raise ValueError("DMTP anchor is outside the target vocabulary")
                    hidden = receive_float(folder / "mtp_hidden.f32", (HIDDEN,))
                    ids = torch.tensor([anchor, t1] + [MASK] * 6, device=DEVICE, dtype=torch.int64)
                    with GPUOnly():
                        proposal = model.propose(hidden, ids)
                    # The six token IDs are the only model output sent to the host.
                    answer = " ".join(map(str, proposal.tolist()))
                epoch, last_serial = current, serial
                publish(reply, f"{serial} {answer}\n")
    except Exception as error:
        publish(folder / "error.txt", f"{type(error).__name__}: {error}\n")
        publish(folder / "error.json", json.dumps({"error": str(error)}))
        raise
    finally:
        ready.unlink(missing_ok=True)
        if handle is not None:
            kernel.CloseHandle(handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "model.safetensors")
    parser.add_argument("--owner-pid", type=int)
    opts = parser.parse_args()
    serve(opts.worker.resolve(), opts.model_dir.resolve(), opts.checkpoint.resolve(), opts.owner_pid)
