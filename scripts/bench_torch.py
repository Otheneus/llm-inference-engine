"""PyTorch eager baseline (HF transformers, fp16, SDPA attention, KV cache),
measured the same way as lie-bench: random prompt of P tokens, TTFT = one
prefill forward, then exactly --gen greedy decode steps.

    python scripts/bench_torch.py <model_dir> [--prompt 128,512] [--batch 1,4,8] [--gen 128] [--reps 5] [--json f]
"""
import argparse
import json
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, DynamicCache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--prompt", default="128,512")
    ap.add_argument("--batch", default="1,4,8")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--json")
    a = ap.parse_args()

    torch.manual_seed(0)
    free0, _ = torch.cuda.mem_get_info()
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.float16).cuda().eval()
    torch.cuda.synchronize()
    V = model.config.vocab_size
    rows = []
    for P in [int(x) for x in a.prompt.split(",")]:
        for B in [int(x) for x in a.batch.split(",")]:
            ttfts, decs = [], []
            torch.cuda.reset_peak_memory_stats()
            for r in range(a.reps + 1):
                ids = torch.randint(100, V, (B, P), device="cuda")
                ids[:, 0] = 1
                with torch.no_grad():
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    cache = DynamicCache()
                    out = model(ids, past_key_values=cache, use_cache=True)
                    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    for _ in range(a.gen):
                        out = model(nxt, past_key_values=cache, use_cache=True)
                        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                    torch.cuda.synchronize()
                    t2 = time.perf_counter()
                if r:
                    # TTFT for one sequence: time the prefill of the first one alone
                    ttfts.append(t1 - t0)
                    decs.append(a.gen * B / (t2 - t1))
            tt, d = statistics.median(ttfts), statistics.median(decs)
            peak = torch.cuda.max_memory_allocated() / 1e6
            print(f"prompt {P:4d}  batch {B} | prefill {tt * 1e3:7.2f} ms ({B * P / tt:6.0f} tok/s) | "
                  f"decode {d:7.1f} tok/s total, {d / B:6.1f} per seq | peak alloc {peak:.0f} MB")
            rows.append({"engine": "torch-eager-fp16", "prompt": P, "batch": B, "gen": a.gen,
                         "ttft_ms": tt * 1e3 if B == 1 else None, "prefill_tok_s": B * P / tt,
                         "decode_tok_s": d, "peak_alloc_mb": peak})
    if a.json:
        with open(a.json, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
