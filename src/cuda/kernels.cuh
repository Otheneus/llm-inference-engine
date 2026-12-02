// CUDA kernels for the inference engine. All launchers take a stream.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(x)                                                                      \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                               \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(e_), __FILE__, __LINE__, \
              cudaGetErrorString(e_));                                                     \
      abort();                                                                             \
    }                                                                                      \
  } while (0)

namespace lie {
namespace kern {

// A run of consecutive query rows of one sequence: rows [row0, row0+n)
// sit at positions [pos0, pos0+n) of KV slot `slot`.
struct AttnTile {
  int row0, n, slot, pos0;
};
constexpr int kAttnRows = 8;  // max rows per tile

// Weight in one of the supported formats; W is [N][K] (out x in).
struct DevWeight {
  int type = 0;  // 0 f16, 1 int8, 2 q4
  int N = 0, K = 0;
  const half* f16 = nullptr;
  const int8_t* q8 = nullptr;
  const float* s8 = nullptr;
  const uint8_t* q4 = nullptr;
  const half* s4 = nullptr;
};

// Activations already quantised for the int8/q4 GEMV (blocks of 32 along K):
// q [rows][K] int8, s [rows][K/32] = (scale, sum of q). Lets producers
// (rmsnorm, silu) emit them so the GEMV skips its own quantise kernel.
struct ActQ {
  int8_t* q = nullptr;
  float2* s = nullptr;
};

void embed(const int* tokens, const half* table, float* x, int T, int D, cudaStream_t s);

// out = rmsnorm(x [+= delta]) * w. delta may be null. rows may be null
// (then row i of out is row i of x) or a list choosing which x rows to use.
void add_rmsnorm(float* x, const half* delta, const float* w, half* out, int T, int D, float eps,
                 const int* rows, cudaStream_t s, ActQ aq = {});

// Y[T][N] = X[T][K] * W^T. OutT = half or float. `scratch` (N*K halves) is
// needed for quantised weights when T > gemv limit.
// `aq`, when set, holds X already quantised (used by the int8/q4 GEMV).
void gemm(const half* X, const DevWeight& W, half* Y, int T, half* scratch, cudaStream_t s, ActQ aq = {});
void gemm(const half* X, const DevWeight& W, float* Y, int T, half* scratch, cudaStream_t s, ActQ aq = {});
// Force a path (benchmarks / tests): 0 auto, 1 gemv, 2 tensor-core tiles, 3 skinny tensor cores.
void set_gemm_path(int path);
constexpr int kGemvMaxRows = 16;   // GEMV kernels handle up to this many rows
// auto path: GEMV up to gemv_auto_rows(type) rows, then the skinny mma.sync kernel
int gemv_auto_rows(int wtype);
constexpr int kSkinnyMaxRows = 16; // skinny tensor-core GEMM up to here (X needs >= 16 rows allocated)

void dequant_to_f16(const DevWeight& W, half* out, cudaStream_t s);

// Applies RoPE to q and k inside qkv ([T][QD + 2*KVD]) and stores k, v at
// their (slot, pos) in the caches ([slot][max_ctx][KVD] for this layer).
void rope_store_kv(half* qkv, const float2* rope_cs, const int* slots, const int* pos, half* k_cache,
                   half* v_cache, int T, int n_heads, int n_kv, int head_dim, int max_ctx, cudaStream_t s);

// Tiled causal attention with online softmax (FlashAttention style) reading
// K/V from the cache. q comes from the qkv buffer (row stride q_stride).
// splits > 1 splits the KV range over blocks (flash-decoding) and merges.
void attention(const half* q, int q_stride, const half* k_cache, const half* v_cache, const AttnTile* tiles,
               int n_tiles, half* out, int T, int n_heads, int n_kv, int head_dim, int max_ctx, int splits,
               int max_kv_len, float* ws, cudaStream_t s);
size_t attention_ws_floats(int T, int n_heads, int head_dim, int splits);

// Tensor-core FlashAttention for long query runs (prefill): tiles of up to
// kFaTileRows consecutive rows of one sequence.
constexpr int kFaTileRows = 64;
void attention_tc(const half* q, int q_stride, const half* k_cache, const half* v_cache, const AttnTile* tiles,
                  int n_tiles, half* out, int n_heads, int n_kv, int head_dim, int max_ctx, cudaStream_t s);

// gu = [gate | up] per row ([T][2H]) -> out [T][H] = silu(gate) * up
void silu_mul(const half* gu, half* out, int T, int H, cudaStream_t s, ActQ aq = {});

}  // namespace kern
}  // namespace lie
