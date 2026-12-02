# LLM inference engine from scratch (C++17 / CUDA)

A Llama-architecture inference engine with **no ML framework**: safetensors loader, BPE tokenizer,
RoPE, grouped-query attention, SwiGLU MLP and sampling in plain C++, then hand-written CUDA kernels
(tensor-core GEMM, fused RMSNorm, tiled FlashAttention-style attention, flash-decoding), a KV cache,
INT8 / 4-bit weight quantisation, continuous batching and an HTTP server that streams tokens.

Every layer is checked against the PyTorch (Hugging Face `transformers`) reference, and speed,
memory and perplexity are measured against PyTorch eager and llama.cpp on the same GPU.

Model used for all numbers: [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
(22 layers, d=2048, 32 query / 4 KV heads, vocab 32000). GPU: NVIDIA RTX 5060 Laptop (8 GB GDDR7,
~380 GB/s), CUDA 12.8, WSL2 Ubuntu 24.04.

### Results at a glance

| | f16 | int8 | q4 |
|---|---:|---:|---:|
| Decode, 1 sequence (tok/s) | **140** | **245** | **350** |
| vs PyTorch eager fp16 (39 tok/s) | 3.6x | 6.4x | 9.1x |
| vs llama.cpp, same format (f16 / q8_0 / q4_0) | 106 % | 113 % | 106 % |
| Decode, 16 sequences batched (tok/s total) | 1608 | 2376 | 2729 |
| vs llama.cpp at batch 16 | 100 % | 100 % | 94 % |
| Time to first token, 512-token prompt | 42.2 ms | 39.6 ms | 41.1 ms |
| vs llama.cpp TTFT (lower is better) | 103 % | 101 % | 102 % |
| Weights in VRAM | 2200 MB | 1168 MB | 742 MB |
| Perplexity, wikitext-2 (fp16 = 8.6571) | 8.6571 | 8.6597 (+0.03 %) | 8.9812 (+3.7 %) |

Single-sequence decode is 6–13 % faster than llama.cpp, batched decode matches it up to 8 sequences
and reaches 94–100 % at 16, and time to first token is within 3 % of llama.cpp and 12–17 % faster
than PyTorch. Details and the honest
gaps are in [Performance](#performance).

## What is inside

```
 text ──► Tokenizer (BPE, byte fallback, special tokens)          src/tokenizer.cpp
            │ ids
            ▼
 Engine: continuous batching + chunked prefill                    src/engine.cpp
   every step = 1 token for each decoding sequence
              + up to 256 prompt tokens of waiting requests
            │ (token, KV slot, position) rows
            ▼
 GpuModel::forward                                                 src/cuda/gpu_model.cu
   embed ─► [ RMSNorm ─► QKV GEMM ─► RoPE + KV-cache write ─► attention ─► O GEMM
             ─► add + RMSNorm ─► gate|up GEMM ─► SiLU·mul ─► down GEMM ] x 22
         ─► add + final RMSNorm (only rows that need logits) ─► lm_head ─► logits
            │
            ▼
 Sampler (greedy / temperature / top-k / top-p) ─► HTTP SSE stream  src/http_server.cpp
```

| Part | Where | Notes |
|---|---|---|
| safetensors loader | `src/safetensors.cpp` | mmap, header JSON parsed by a 200-line JSON parser (`src/json.cpp`), bf16/f16/f32 |
| Tokenizer | `src/tokenizer.cpp` | reads HF `tokenizer.json`; rank-ordered BPE with a heap (O(n log n), whole documents), byte fallback, special-token splitting, Metaspace "first" rule like HF / sentencepiece |
| CPU reference | `src/cpu_model.cpp` | fp32, OpenMP; the readable version of the maths, used as ground truth |
| GEMM, 1–4 rows | `kernels.cu: gemv_*` | one warp per output row, each weight read once for all sequences; 330–340 GB/s on the big fp16 matrices |
| GEMM, 2–16 rows (batched decode) | `kernels.cu: gemm_skinny` | raw `mma.sync` m16n8k16: 16 weight rows per block, K split over warps, tokens as the MMA N side; a K permutation lets every lane load fragments straight from global memory with 16-byte loads; int8 / q4 dequantised in registers with the 0x6400 magic-number trick |
| GEMM, many rows (prefill) | `kernels.cu: gemm_tc` | `ldmatrix` + `mma.sync`, 128x128x32 tiles, `cp.async` pipeline with one barrier per K tile; fp16 accumulation inside each 32-wide K tile (2x tensor rate on GeForce) flushed to fp32 accumulators; int8 / q4 weights dequantised on the way into shared memory |
| Quantised GEMV | `kernels.cu: gemv_int8 / gemv_q4` | activations quantised to int8 per 32 values (fused into RMSNorm and SiLU kernels), dot products with `__dp4a` |
| RMSNorm | `add_rmsnorm_kernel` | residual add + norm + fp16 cast (+ int8 activation quant) in one pass |
| RoPE + KV cache | `rope_store_kv_kernel` | rotates q/k in place (HF `rotate_half` layout) and writes k, v into the slot's cache |
| Attention, prefill | `attn_tc_kernel` | FlashAttention-2: 64 query rows per block, K/V tiles in shared memory, S, P and O never leave registers (`mma.sync` layouts; S's accumulator layout is reused as P's A operand, V via `ldmatrix.trans`), row max/sum with quad shuffles; head_dim 64 and 128 |
| Attention, decode | `attn_kernel` + `attn_combine` | one warp per query head sharing a KV head (GQA), K/V tiles in shared memory, online softmax; KV range split over blocks (flash-decoding) so one sequence still fills the GPU |
| SwiGLU | `silu_mul_kernel` | fused gate·SiLU·up (+ int8 quant of the result) |
| CUDA graphs | `GpuModel::forward` | each decode batch size is captured once and replayed (≈ 230 launches -> 1) |
| Weight formats | `src/quant.cpp` | f16; INT8 per-row symmetric; Q4 = groups of 32 with an fp16 scale (same as llama.cpp Q4_0) |
| Continuous batching | `src/engine.cpp` | KV cache split into slots; requests join / leave every step; chunked prefill bounds decode stalls |
| HTTP server | `src/http_server.cpp` | POSIX sockets, Server-Sent Events, `/generate`, OpenAI-style `/v1/chat/completions` (streaming or not), `/health`, `/stats`, demo page at `/` |

## Correctness

Each stage was checked against PyTorch before moving on (raw output in `results/`).

| Check | Result |
|---|---|
| Tokenizer vs HF tokenizer (`verify_tokenizer.py`): 13 edge cases (unicode, emoji, code, specials in text, chat template) + 2,904 wikitext lines | **2,917 / 2,917** id-for-id identical, decode identical |
| C++ fp32 reference vs HF fp32, every layer (embed, attn out, MLP out, residual of all 22 layers, final norm, logits) | worst relative error **6.6e-6**, top-1 100 % |
| CUDA fp16 engine vs HF fp32, every layer, 6- and 37-token prompts (both attention paths) | worst relative error ≤ 5.8e-3 (fp16 rounding of the final norm), cosine ≥ 0.999999, **top-1 100 %** |
| GPU kernels vs CPU maths (`lie-kernel-tests`): GEMV / tensor-core GEMM for f16, int8, q4 at 1–300 rows, both attention kernels incl. flash-decoding splits | all pass (fp16 paths ≤ 1e-5 rel, quantised-activation GEMV ≤ 6e-3) |
| Perplexity, wikitext-2 test, ctx 512 (same method as llama.cpp): engine fp16 vs PyTorch fp16 | **8.6572 vs 8.6573** |

The layer check is one command:

```bash
./build/lie-run models/tinyllama "The capital of France is" -n 8 --dump /tmp/d
python scripts/verify_layers.py models/tinyllama /tmp/d
```

## Performance

All numbers: RTX 5060 Laptop GPU (60 W), median of 5 runs after a warm-up run, greedy decoding of
exactly 128 tokens (EOS ignored), random prompt tokens. PyTorch = HF `transformers` 5.x fp16 eager
with SDPA attention and a KV cache. llama.cpp = commit `ee46715`, CUDA build, `llama-bench`,
`llama-batched-bench`, `llama-perplexity`, GGUF converted from the same checkpoint. Raw output is in
[`results/`](results), the tables come from `scripts/make_tables.py`.

### Single sequence

| Engine | Weights | Weights in VRAM | TTFT (512 tok) | Prefill tok/s | Decode tok/s | Perplexity |
|---|---|---:|---:|---:|---:|---:|
| PyTorch eager (HF) | fp16 | 2200 MB | 47.9 ms | 10685 | 38.5 | 8.6573 |
| **lie** | f16 | 2200 MB | 42.2 ms | 12124 | **140.0** | 8.6571 |
| **lie** | int8 | 1168 MB | 39.6 ms | 12942 | **244.9** | 8.6597 |
| **lie** | q4 | 742 MB | 41.1 ms | 12446 | **349.5** | 8.9812 |
| llama.cpp | f16 | 2200 MB | 41.0 ms | 12499 | 131.6 | 8.6613 |
| llama.cpp | q8_0 | 1169 MB | 39.1 ms | 13095 | 216.7 | 8.6640 |
| llama.cpp | q4_0 | 636 MB | 40.4 ms | 12679 | 328.3 | 8.9997 |

Decode = after a 128-token prompt (llama.cpp `tg128` starts from an empty context). Perplexity:
wikitext-2 test, 512-token chunks, second half of each chunk scored, identical method in all three.

- **Decode is memory bound.** The f16 model streams 2.07 GB of weights per token; 140 tok/s is
  ~290 GB/s, about 76 % of the card's ~380 GB/s. The GEMV kernel alone reaches 330–340 GB/s on the
  large matrices; the rest is ~230 small kernels per token (CUDA graphs remove the launch cost, not
  the per-kernel ramp-up and tail).
- **PyTorch eager is CPU bound** at small batch: ~39 tok/s whatever the weight size, because each
  token is hundreds of Python-dispatched kernels. The engine replays one CUDA graph per step.
- **Quantisation**: int8 per-row loses 0.03 % perplexity for 1.8x speed, q4 (Q4_0 format) 3.7 %
  for 2.6x — the same trade-off as llama.cpp's q8_0 / q4_0 (+0.03 % / +3.9 %). The lm_head stays
  int8 in both quantised modes (llama.cpp keeps it at q6_K).
- **Prefill** is compute bound (~1 TFLOP of GEMMs for a 512-token prompt). A microbenchmark
  showed this GeForce part runs fp16-accumulate MMAs at 2x the fp32-accumulate rate (74 vs 37
  TFLOPS peak), so the prefill GEMM sums each 32-wide K tile in fp16 and adds it into fp32
  accumulators: the fp16 partials never hold more than 32 products, kernel tests stay at ~3e-4
  relative error (below fp16's own rounding) and wikitext perplexity is unchanged to 4 decimals.
  With `ldmatrix` + `mma.sync` and a single-barrier `cp.async` pipeline the GEMMs went from ~25 to
  31–34 TFLOPS sustained (cuBLAS fp32-accumulate: 25); the FlashAttention-2 rewrite (everything in
  registers) halved prefill attention time again. TTFT for 512 tokens: 56.8 -> 42.2 ms (f16).

### Batched decode (continuous batching, prompt 128, tok/s summed over sequences)

| Engine | Weights | batch 1 | batch 4 | batch 8 | batch 16 |
|---|---|---:|---:|---:|---:|
| PyTorch eager | fp16 | 39 | 150 | 299 | 604 |
| lie | f16 | 140 | 517 | **936** | **1608** |
| lie | int8 | 245 | **846** | **1483** | 2376 |
| lie | q4 | 349 | **1077** | **1733** | 2729 |
| llama.cpp | f16 | 131 | 466 | 899 | 1604 |
| llama.cpp | q8_0 | 224 | 752 | 1425 | 2386 |
| llama.cpp | q4_0 | 330 | 994 | 1401 | 2911 |

Batched decode is still memory bound, so the goal is to read every weight once per step no matter
how many sequences there are, without letting the arithmetic become the bottleneck:

- **1–4 rows (q4), 1–2 rows (f16), 1 row (int8)**: CUDA-core GEMV, one warp per weight row.
- **More rows**: `gemm_skinny`, written with raw `mma.sync.m16n8k16` PTX. Weights are the 16-row A
  operand, the sequences are the 8- or 16-wide N side. Normally A fragments need `ldmatrix` from
  shared memory; here K is permuted inside each 64-wide chunk so that the fragment a lane needs is 16
  contiguous k of one row — a plain 16-byte global load. A and B use the same permutation, so the
  dot product is unchanged. No shared-memory staging, next chunk prefetched into registers, int8 / q4
  turned into fp16 pairs with `PRMT` + one `HSUB2`/`HFMA2`.

The first version of this kernel (WMMA, weights staged through shared memory) reached about half the
DRAM bandwidth: batch 16 went from 1340 / 1745 / 1884 tok/s to 1605 / 2316 / 2679 (f16 / int8 / q4)
with the rewrite, and batch 8 from 707 / 1071 / 1235 to 950 / 1457 / 1641.

### HTTP server under load

`lie-server --wtype q4 --max-batch 16`, `scripts/load_test.py`: each client sends chat prompts in a
loop with streaming on (temperature 0.7, 128 new tokens).

| Concurrent clients | Total tok/s | tok/s per request | TTFT p50 | TTFT p95 |
|---:|---:|---:|---:|---:|
| 1 | 293 | 298 | 11.0 ms | 12.1 ms |
| 4 | 823 | 212 | 17.7 ms | 26.3 ms |
| 8 | 1269 | 165 | 32.5 ms | 36.9 ms |
| 16 | 2306 | 152 | 48.4 ms | 66.2 ms |

New requests join the running batch every step; their prompts are prefilled in chunks of at most
256 tokens packed into the same forward pass as the decoding sequences, so a long prompt does not
freeze everyone else's stream.

### Where the time goes

`lie-bench --profile` (CUDA events around every kernel group, graphs off, so absolute times include
event overhead). Share of GPU time over a 512-token prefill + 128 decode steps:

| Kernel group | f16 | q4 |
|---|---:|---:|
| GEMM gate+up (2 x 5632 x 2048) | 40.2 % | 26.3 % |
| GEMM down (2048 x 5632) | 20.5 % | 14.7 % |
| GEMM qkv (2560 x 2048) | 10.6 % | 13.6 % |
| GEMM o (2048 x 2048) | 8.4 % | 12.6 % |
| attention (prefill FlashAttention-2 + decode split-KV) | 6.9 % | 9.5 % |
| lm_head (32000 x 2048) | 4.7 % | 5.1 % |
| RMSNorm (+ residual add, + int8 activation quant) | 5.1 % | 11.5 % |
| RoPE + KV write, SiLU·mul, embedding | 3.6 % | 6.7 % |

With q4 the weight GEMMs shrink 2.6x, so the small fused kernels (norm, RoPE, SiLU) become a
visible share: the next speed-up is fusing them into the GEMV prologue/epilogue.

## Build and run

Needs CMake ≥ 3.24, a C++17 compiler with OpenMP and the CUDA toolkit (12.8+ for RTX 50xx; set
`-DCMAKE_CUDA_ARCHITECTURES=86` etc. for older cards). Without CUDA only the CPU reference builds.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# model (any Llama-architecture HF checkpoint with head_dim 64 or 128)
huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --local-dir models/tinyllama

./build/lie-run models/tinyllama "Explain the KV cache in two sentences." --chat -n 128 --wtype q4
./build/lie-server models/tinyllama --wtype q4 --max-batch 16 --port 8080
curl -N localhost:8080/generate -d '{"prompt": "Write a haiku about GPUs", "chat": true, "max_tokens": 64, "temperature": 0.7}'
# any OpenAI client works too
curl localhost:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hi!"}], "max_tokens": 32}'
```

| Tool | Purpose |
|---|---|
| `lie-run` | generate text; `--dump dir` writes every layer's activations, `--profile` prints time per kernel group |
| `lie-server` | HTTP server with continuous batching, streams tokens (SSE) |
| `lie-bench` | TTFT, decode tok/s, batched throughput and GPU memory for each weight format |
| `lie-ppl` | perplexity, llama.cpp method (so numbers compare 1:1 with `llama-perplexity`) |
| `lie-cpu` | fp32 CPU reference generation / dumps |
| `lie-tokenize` | tokenizer CLI used by the tokenizer test |
| `lie-tests`, `lie-kernel-tests` | unit tests (no model needed); `lie-kernel-tests --bench` = GEMV bandwidth |

Python helpers in `scripts/` (need `torch`, `transformers`):

| Script | Purpose |
|---|---|
| `verify_layers.py` | compares every dumped activation with HF transformers (max error, cosine, top-1) |
| `verify_tokenizer.py` | id-for-id tokenizer comparison with the HF tokenizer (incl. wikitext lines) |
| `ppl_torch.py`, `bench_torch.py` | PyTorch baselines measured the same way as `lie-ppl` / `lie-bench` |
| `setup_llamacpp.sh` | builds llama.cpp (CUDA) and makes f16 / q8_0 / q4_0 GGUFs of the same model |
| `run_benchmarks.sh` | runs everything above and stores the raw output in `results/` |
| `load_test.py` | concurrent streaming clients against `lie-server` |

## Layout

```
src/            json, safetensors, tokenizer, config, cpu_model, quant, sampler, engine, http_server
src/cuda/       kernels.cu (all kernels), gpu_model.cu (weights, KV cache, forward, CUDA graphs)
tools/          run, server, bench, ppl, cpu_ref, tokenize
tests/          test_main.cpp (CPU unit tests), test_kernels.cu (GPU kernels vs CPU maths)
scripts/        PyTorch / llama.cpp baselines, verification, load test
results/        raw benchmark output used in this README
```

## Limitations

- Llama-family decoders only: no RoPE scaling (Llama 3.1+), sliding window or MoE yet.
- One GPU. The KV cache is a fixed number of slots x max context (no paging), stored in fp16.
- Q4 is plain round-to-nearest (Q4_0 style), no AWQ / GPTQ calibration.
- Sampling runs on the CPU (parallel over sequences); no repetition penalty or stop strings.
- The HTTP server is minimal: thread per connection, no keep-alive, TLS or auth.
