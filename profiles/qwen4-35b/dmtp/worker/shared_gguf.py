"""Read the original Qwen4 target embedding and output rows for the DMTP worker."""
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


class SharedGGUF:
    def __init__(self, model_dir, device):
        root = Path(model_dir)
        self.device = device
        sys.path.insert(0, str(root / "strata-native" / "terminal" / "tools"))
        from iq_pack import Model

        model = Model(root / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")

        def upload(name, fmt, row_bytes):
            gguf, tensor, mapped, _ = model.where[name]
            if tensor.type_name != fmt or list(tensor.shape) != [2048, 248320]:
                raise ValueError(f"Unexpected {name} format or dimensions")
            start = gguf.data_start + tensor.offset
            # The host view and copy preserve packed bytes. Dequantization runs on HIP.
            data = mapped[start:start + tensor.expected_bytes()].reshape(248320, row_bytes)
            return torch.from_numpy(data).to(device)

        self.embeddings = upload("token_embd.weight", "Q5_K", 8 * 176)
        self.head = upload("output.weight", "Q8_0", 64 * 34)
        self.high_bit_index = torch.arange(8, device=device, dtype=torch.int32)[None, :, None]

    def embedding(self, token_ids):
        raw = self.embeddings.index_select(0, token_ids).reshape(-1, 176)
        d = raw[:, :2].contiguous().view(torch.float16).float()
        m = raw[:, 2:4].contiguous().view(torch.float16).float()
        scales = raw[:, 4:16].int()
        scale = torch.cat((scales[:, :4] & 63,
                           (scales[:, 8:] & 15) | ((scales[:, :4] >> 6) << 4)), dim=1)
        minimum = torch.cat((scales[:, 4:8] & 63,
                             (scales[:, 8:] >> 4) | ((scales[:, 4:8] >> 6) << 4)), dim=1)
        quant = raw[:, 48:].reshape(-1, 4, 32).int()
        low = torch.stack((quant & 15, quant >> 4), dim=2).reshape(-1, 8, 32)
        high = (raw[:, None, 16:48].int() >> self.high_bit_index) & 1
        rows = (d * scale)[:, :, None] * (low + 16 * high) - (m * minimum)[:, :, None]
        return rows.reshape(-1, 2048).to(torch.bfloat16)

    def logits(self, hidden):
        # Limit temporary dequantized head storage while scoring the entire vocabulary.
        parts = []
        for chunk in self.head.split(4096, dim=0):
            blocks = chunk.reshape(-1, 64, 34)
            scale = blocks[:, :, :2].contiguous().view(torch.float16).float()
            quant = blocks[:, :, 2:].contiguous().view(torch.int8).float()
            weight = (scale * quant).reshape(-1, 2048).to(torch.bfloat16)
            parts.append(F.linear(hidden, weight).float())
        return torch.cat(parts, dim=-1)
