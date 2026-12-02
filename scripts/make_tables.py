"""Turn results/ (written by run_benchmarks.sh) into the markdown tables of the README.

    python scripts/make_tables.py [results_dir]
"""
import glob
import json
import os
import re
import sys

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")


def jl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


lie = jl(os.path.join(R, "lie_bench.jsonl"))
torch = jl(os.path.join(R, "torch_bench.jsonl"))


def find(rows, **kw):
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


# llama.cpp: llama-bench json (batch 1) and batched-bench text (multi sequence)
lcpp = {}
for q in ["f16", "q8_0", "q4_0"]:
    p = os.path.join(R, f"llamacpp_bench_{q}.json")
    if os.path.exists(p):
        for e in json.load(open(p)):
            lcpp[(q, "size")] = e["model_size"]
            if e["n_gen"] == 0:
                lcpp[(q, "pp", e["n_prompt"])] = e["avg_ts"]
            else:
                lcpp[(q, "tg", e["n_gen"])] = e["avg_ts"]
    p = os.path.join(R, f"llamacpp_batched_{q}.txt")
    if os.path.exists(p):
        for line in open(p):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 10 and cells[0].isdigit():
                # PP TG B N_KV T_PP S_PP T_TG S_TG T S
                lcpp[(q, "batched_tg", int(cells[2]))] = float(cells[7])

ppl = {}
for line in open(os.path.join(R, "lie_ppl.txt")) if os.path.exists(os.path.join(R, "lie_ppl.txt")) else []:
    m = re.match(r"(\w+)\s+ppl ([\d.]+)", line)
    if m:
        ppl[("lie", m.group(1))] = float(m.group(2))
for q in ["f16", "q8_0", "q4_0"]:
    p = os.path.join(R, f"llamacpp_ppl_{q}.txt")
    if os.path.exists(p):
        m = re.search(r"PPL = ([\d.]+)", open(p).read())
        if m:
            ppl[("lcpp", q)] = float(m.group(1))
p = os.path.join(R, "torch_ppl.txt")
if os.path.exists(p):
    m = re.search(r"ppl ([\d.]+)", open(p).read())
    if m:
        ppl[("torch", "f16")] = float(m.group(1))

LQ = {"f16": "f16", "int8": "q8_0", "q4": "q4_0"}
print("### Single sequence: TTFT for a 512-token prompt, decode speed after a 128-token prompt\n")
print("| Engine | Weights | Weights in VRAM | TTFT (512 tok) | Prefill tok/s | Decode tok/s | Perplexity |")
print("|---|---|---:|---:|---:|---:|---:|")
t, t128 = find(torch, prompt=512, batch=1), find(torch, prompt=128, batch=1)
if t:
    print(f"| PyTorch eager (HF) | fp16 | 2200 MB | {t['ttft_ms']:.1f} ms | {t['prefill_tok_s']:.0f} | "
          f"{t128['decode_tok_s']:.1f} | {ppl.get(('torch', 'f16'), float('nan')):.4f} |")
for w in ["f16", "int8", "q4"]:
    r, r128 = find(lie, wtype=w, prompt=512, batch=1), find(lie, wtype=w, prompt=128, batch=1)
    if not r:
        continue
    print(f"| **lie** | {w} | {r['weights_mb']:.0f} MB | {r['ttft_ms']:.1f} ms | {r['prefill_tok_s']:.0f} | "
          f"**{r128['decode_tok_s']:.1f}** | {ppl.get(('lie', w), float('nan')):.4f} |")
for w in ["f16", "int8", "q4"]:
    q = LQ[w]
    if (q, "tg", 128) in lcpp:
        pp = lcpp.get((q, "pp", 512), float("nan"))
        print(f"| llama.cpp | {q} | {lcpp.get((q, 'size'), 0) / 1e6:.0f} MB | {512 / pp * 1e3:.1f} ms | {pp:.0f} | "
              f"{lcpp[(q, 'tg', 128)]:.1f} | {ppl.get(('lcpp', q), float('nan')):.4f} |")

print("\n### Decode throughput vs batch size (prompt 128, tok/s summed over sequences)\n")
bs = sorted({r["batch"] for r in lie})
print("| Engine | Weights | " + " | ".join(f"batch {b}" for b in bs) + " |")
print("|---|---|" + "---:|" * len(bs))
print("| PyTorch eager | fp16 | " + " | ".join(
    f"{find(torch, prompt=128, batch=b)['decode_tok_s']:.0f}" if find(torch, prompt=128, batch=b) else "" for b in bs) + " |")
for w in ["f16", "int8", "q4"]:
    print(f"| lie | {w} | " + " | ".join(
        f"{find(lie, wtype=w, prompt=128, batch=b)['decode_tok_s']:.0f}" if find(lie, wtype=w, prompt=128, batch=b)
        else "" for b in bs) + " |")
for w in ["f16", "int8", "q4"]:
    q = LQ[w]
    print(f"| llama.cpp | {q} | " + " | ".join(
        f"{lcpp[(q, 'batched_tg', b)]:.0f}" if (q, "batched_tg", b) in lcpp else "" for b in bs) + " |")
