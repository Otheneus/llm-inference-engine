"""Compare every layer of the C++ engine with the PyTorch (HF transformers) reference.

    python scripts/verify_layers.py <model_dir> <dump_dir> [--device cuda] [--dtype float32]

<dump_dir> is written by `lie-cpu ... --dump dir` or `lie-run ... --dump dir`
(it holds tokens.txt and <name>.bin files: int32 rows, int32 cols, float32 data).
The same token ids are fed to HF and each activation is compared.
"""
import argparse
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def load_bin(path):
    with open(path, "rb") as f:
        r, c = np.frombuffer(f.read(8), dtype=np.int32)
        return np.frombuffer(f.read(), dtype=np.float32).reshape(r, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("dump_dir")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--tol", type=float, default=None, help="max allowed relative error (exit 1 above)")
    a = ap.parse_args()

    ids = [int(x) for x in open(os.path.join(a.dump_dir, "tokens.txt")).read().split()]
    dtype = getattr(torch, a.dtype)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=dtype).to(a.device).eval()

    ref = {}

    def hook(name, idx=None):
        def fn(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            ref[name] = t[0].float().cpu().numpy()
        return fn

    hs = []
    m = model.model
    hs.append(m.embed_tokens.register_forward_hook(hook("embed")))
    for i, layer in enumerate(m.layers):
        hs.append(layer.self_attn.register_forward_hook(hook(f"layer{i}.attn_out")))
        hs.append(layer.mlp.register_forward_hook(hook(f"layer{i}.mlp_out")))
        hs.append(layer.register_forward_hook(hook(f"layer{i}.out")))
    hs.append(m.norm.register_forward_hook(hook("final_norm")))
    with torch.no_grad():
        out = model(torch.tensor([ids], device=a.device))
    ref["logits"] = out.logits[0].float().cpu().numpy()

    rows = []
    worst = 0.0
    names = sorted(f[:-4] for f in os.listdir(a.dump_dir) if f.endswith(".bin"))
    order = {"embed": -1, "final_norm": 1e9, "logits": 1e9 + 1}

    def key(n):
        if n in order:
            return (order[n], n)
        l, rest = n.split(".", 1)
        return (int(l[5:]), ["q_rope", "k_rope", "attn_out", "mlp_out", "out"].index(rest) if rest in
                ["q_rope", "k_rope", "attn_out", "mlp_out", "out"] else 9)

    for n in sorted(names, key=key):
        if n not in ref:
            continue
        mine = load_bin(os.path.join(a.dump_dir, n + ".bin"))
        theirs = ref[n][-mine.shape[0]:]  # engine may dump only the last rows
        diff = np.abs(mine - theirs)
        rel = diff.max() / (np.abs(theirs).max() + 1e-12)
        cos = float((mine * theirs).sum() / (np.linalg.norm(mine) * np.linalg.norm(theirs) + 1e-12))
        worst = max(worst, rel)
        rows.append((n, mine.shape, diff.max(), rel, cos))

    print(f"{'tensor':22s} {'shape':>12s} {'max_abs_err':>12s} {'rel_err':>10s} {'cosine':>10s}")
    for n, s, d, r, c in rows:
        print(f"{n:22s} {str(s):>12s} {d:12.3e} {r:10.3e} {c:10.6f}")
    mine_l = load_bin(os.path.join(a.dump_dir, "logits.bin"))
    agree = (mine_l.argmax(-1) == ref["logits"][-mine_l.shape[0]:].argmax(-1)).mean()
    print(f"\n{len(rows)} tensors compared, worst rel err {worst:.3e}, top-1 agreement {agree * 100:.1f}%")
    for h in hs:
        h.remove()
    if a.tol is not None and worst > a.tol:
        sys.exit(1)


if __name__ == "__main__":
    main()
