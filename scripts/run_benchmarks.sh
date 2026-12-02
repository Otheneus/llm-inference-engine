#!/usr/bin/env bash
# Runs every measurement in the README and stores raw output in results/.
#   scripts/run_benchmarks.sh <model_dir> <build_dir> <python> [llama.cpp work dir] [wiki.test.raw]
set -euo pipefail
MODEL=$1
BUILD=$2
PY=$3
LCPP=${4:-}
WIKI=${5:-}
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=$HERE/results
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$OUT/gpu.txt"

echo "== lie: correctness"
"$BUILD/lie-kernel-tests" | tee "$OUT/kernel_tests.txt"
mkdir -p /tmp/lie_dump && rm -f /tmp/lie_dump/*
"$BUILD/lie-run" "$MODEL" "The capital of France is" -n 8 --dump /tmp/lie_dump >/dev/null 2>&1
$PY "$HERE/scripts/verify_layers.py" "$MODEL" /tmp/lie_dump 2>/dev/null | tee "$OUT/verify_layers_gpu_f16.txt"

echo "== lie: speed"
rm -f "$OUT/lie_bench.jsonl"
"$BUILD/lie-bench" "$MODEL" --prompt 128,512 --batch 1,4,8,16 --gen 128 --reps 5 --json "$OUT/lie_bench.jsonl" \
  | tee "$OUT/lie_bench.txt"
"$BUILD/lie-bench" "$MODEL" --wtype q4,f16 --prompt 512 --batch 1 --gen 128 --reps 2 --profile \
  | tee "$OUT/lie_profile.txt"

echo "== lie-server load test (q4, continuous batching)"
"$BUILD/lie-server" "$MODEL" --wtype q4 --max-batch 16 --port 8097 2>/dev/null &
SRV=$!
for _ in $(seq 120); do curl -s localhost:8097/health >/dev/null && break; sleep 1; done
$PY -I "$HERE/scripts/load_test.py" --url http://127.0.0.1:8097 --clients 1,4,8,16 --requests 48   --json "$OUT/server_load.json" | tee "$OUT/server_load.txt"
kill $SRV

echo "== PyTorch eager"
rm -f "$OUT/torch_bench.jsonl"
$PY "$HERE/scripts/bench_torch.py" "$MODEL" --prompt 128,512 --batch 1,4,8,16 --gen 128 --reps 5 \
  --json "$OUT/torch_bench.jsonl" 2>/dev/null | tee "$OUT/torch_bench.txt"

if [ -n "$WIKI" ]; then
  echo "== perplexity (wikitext-2 test, ctx 512)"
  "$BUILD/lie-ppl" "$MODEL" "$WIKI" 2>/dev/null | tee "$OUT/lie_ppl.txt"
  $PY "$HERE/scripts/ppl_torch.py" "$MODEL" "$WIKI" 2>/dev/null | grep ppl | tee "$OUT/torch_ppl.txt"
fi

if [ -n "$LCPP" ]; then
  echo "== llama.cpp"
  B=$LCPP/llama.cpp/build/bin
  (cd "$LCPP/llama.cpp" && git log -1 --format='%h %cs') > "$OUT/llamacpp_version.txt"
  for q in f16 q8_0 q4_0; do
    "$B/llama-bench" -m "$LCPP/model-$q.gguf" -p 128,512 -n 128 -ngl 99 -r 5 -o json > "$OUT/llamacpp_bench_$q.json"
    "$B/llama-batched-bench" -m "$LCPP/model-$q.gguf" -c 8192 -npp 128 -ntg 128 -npl 1,4,8,16 -ngl 99 \
      2>/dev/null | tee "$OUT/llamacpp_batched_$q.txt"
    if [ -n "$WIKI" ]; then
      "$B/llama-perplexity" -m "$LCPP/model-$q.gguf" -f "$WIKI" -c 512 -ngl 99 2>&1 | grep -E "Final estimate" \
        | tee "$OUT/llamacpp_ppl_$q.txt"
    fi
  done
fi
echo "done: $OUT"
