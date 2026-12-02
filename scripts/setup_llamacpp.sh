#!/usr/bin/env bash
# Build llama.cpp with CUDA and make GGUF files (f16, q8_0, q4_0) of the model
# for the baseline comparison.
#   scripts/setup_llamacpp.sh <model_dir> <work_dir> [python]
# Needs nvcc + cuBLAS. Without a system CUDA, set CUDA_HOME to a folder made
# from NVIDIA's redist tarballs (cuda_nvcc, cuda_cudart, cuda_cccl, libcublas).
set -euo pipefail
MODEL=$1
WORK=$2
PY=${3:-python3}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
mkdir -p "$WORK"
cd "$WORK"
[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp
cd llama.cpp
git log -1 --format='llama.cpp commit %h (%cs)'
PATH=$CUDA_HOME/bin:$PATH cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-120} \
  -DCUDAToolkit_ROOT="$CUDA_HOME" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,$CUDA_HOME/lib64" -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath,$CUDA_HOME/lib64" >/dev/null
PATH=$CUDA_HOME/bin:$PATH cmake --build build -j "$(nproc)" --target llama-bench llama-batched-bench llama-perplexity llama-quantize >/dev/null
$PY -m pip install -q gguf 2>/dev/null || true
$PY convert_hf_to_gguf.py "$MODEL" --outtype f16 --outfile "$WORK/model-f16.gguf"
for q in Q8_0 Q4_0; do
  ./build/bin/llama-quantize "$WORK/model-f16.gguf" "$WORK/model-${q,,}.gguf" $q >/dev/null 2>&1
done
ls -la "$WORK"/*.gguf
