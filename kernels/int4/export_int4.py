import sys
import struct
import torch
import numpy as np
from pathlib import Path

repo = Path.home() / "research/llama2.c"
sys.path.insert(0, str(repo))

from export import load_checkpoint, serialize_fp32

model = load_checkpoint(str(repo / "stories15M.pt"))
p = model.params
GS = 32
hidden_dim = model.layers[0].feed_forward.w1.weight.shape[0]

assert p.dim % GS == 0 and hidden_dim % GS == 0

weights = [model.tok_embeddings.weight]

for name in ["wq", "wk", "wv", "wo"]:
    weights.extend(
        getattr(layer.attention, name).weight
        for layer in model.layers
    )

for name in ["w1", "w2", "w3"]:
    weights.extend(
        getattr(layer.feed_forward, name).weight
        for layer in model.layers
    )

shared = torch.equal(
    model.tok_embeddings.weight, model.output.weight
)

if not shared:
    weights.append(model.output.weight)

kv_heads = p.n_heads if p.n_kv_heads is None else p.n_kv_heads

with open("stories15M_q4.bin", "wb") as f:
    header = struct.pack(
        "<II7iBi", 0x616b3432, 4,
        p.dim, hidden_dim, p.n_layers,
        p.n_heads, kv_heads, p.vocab_size,
        p.max_seq_len, int(shared), GS
    )
    f.write(header.ljust(256, b"\0"))

    for layer in model.layers:
        serialize_fp32(f, layer.attention_norm.weight)
    for layer in model.layers:
        serialize_fp32(f, layer.ffn_norm.weight)
    serialize_fp32(f, model.norm.weight)

    for i, w in enumerate(weights):
        a = w.detach().cpu().float().reshape(-1, GS)

        scale = a.abs().amax(dim=1) / 7
        safe = torch.where(scale == 0, 1.0, scale)

        q = torch.round(a / safe[:, None])
        q = q.clamp(-7, 7).to(torch.int32)

        # Pack eight INT4 values into one UINT32
        lanes = q.numpy().reshape(-1, 8).astype(np.uint32)
        packed = np.bitwise_or.reduce(
            (lanes & 0xF) << np.arange(0, 32, 4, dtype=np.uint32),
            axis=1
        )

        f.write(packed.astype("<u4").tobytes())
        serialize_fp32(f, scale)

        err = (a - q * scale[:, None]).abs().max().item()
        print(f"{i+1}/{len(weights)} Q4 packed, max error={err:.8f}")

print("Export completed!")
