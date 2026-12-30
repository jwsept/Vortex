import torch
import numpy as np
import struct
from pathlib import Path

src = Path.home() / "research/llama2.c/stories15M.bin"
dst = Path("stories15M_bf16.bin")

errors = []

with open(src, "rb") as f, open(dst, "wb") as out:

    header = f.read(28)
    dim, hidden, layers, heads, kv_heads, vocab, seq = \
        struct.unpack("<7i", header)

    shared = vocab > 0
    vocab = abs(vocab)
    kv_dim = dim * kv_heads // heads
    head_size = dim // heads

    out.write(b"BF16")
    out.write(header)

    def convert(name, size, bf16=True):
        data = np.fromfile(f, dtype="<f4", count=size)
        assert len(data) == size

        if bf16:
            x = torch.from_numpy(data)
            q = x.to(torch.bfloat16)

            err = (x - q.float()).abs().max().item()
            errors.append(err)

            out.write(q.view(torch.int16).numpy().tobytes())

            print(f"{name}: BF16, max error={err:.8f}")
        else:
            out.write(data.tobytes())
            print(f"{name}: FP32")

    convert("Embedding", vocab * dim)

    convert("Attention Norm", layers * dim, False)

    convert("WQ", layers * dim * dim)
    convert("WK", layers * dim * kv_dim)
    convert("WV", layers * dim * kv_dim)
    convert("WO", layers * dim * dim)

    convert("FFN Norm", layers * dim, False)

    convert("W1", layers * dim * hidden)
    convert("W2", layers * dim * hidden)
    convert("W3", layers * dim * hidden)

    convert("Final Norm", dim, False)

    convert("RoPE cos", seq * head_size // 2, False)
    convert("RoPE sin", seq * head_size // 2, False)

    if not shared:
        convert("Classifier", vocab * dim)

    assert f.read(1) == b""

print("\nMax BF16 weight error:", max(errors))
print("Export completed!")
