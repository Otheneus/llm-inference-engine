"""PyTorch (HF transformers) perplexity with the same llama.cpp-style method
as lie-ppl: one tokenisation, ctx-sized chunks starting with BOS, score the
second half of each chunk.

    python scripts/ppl_torch.py <model_dir> <wiki.test.raw> [--ctx 512] [--chunks N] [--dtype float16]
"""
import argparse
import math
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("text")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=10**9)
    ap.add_argument("--dtype", default="float16")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=getattr(torch, a.dtype)).cuda().eval()
    text = open(a.text, encoding="utf-8").read()
    ids = tok(text).input_ids
    n = min(len(ids) // a.ctx, a.chunks)
    nll, count = 0.0, 0
    t0 = time.time()
    with torch.no_grad():
        for c in range(n):
            chunk = ids[c * a.ctx:(c + 1) * a.ctx]
            chunk[0] = tok.bos_token_id
            x = torch.tensor([chunk], device="cuda")
            logits = model(x).logits[0].float()
            lp = torch.log_softmax(logits, dim=-1)
            first = a.ctx // 2
            tgt = x[0, first + 1:]
            nll += -lp[first:a.ctx - 1].gather(1, tgt[:, None]).sum().item()
            count += a.ctx - 1 - first
    print(f"torch-{a.dtype} ppl {math.exp(nll / count):.4f} ({n} chunks x {a.ctx}, {len(ids)} tokens, "
          f"{time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
