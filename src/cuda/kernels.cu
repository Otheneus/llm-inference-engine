#include <mma.h>

#include <algorithm>
#include <cfloat>

#include "kernels.cuh"

namespace lie {
namespace kern {

using namespace nvcuda;

// ---------------------------------------------------------------- helpers

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}

template <typename T>
__device__ __forceinline__ T from_float(float v);
template <>
__device__ __forceinline__ float from_float<float>(float v) { return v; }
template <>
__device__ __forceinline__ half from_float<half>(float v) {
  return __float2half(fminf(fmaxf(v, -65504.f), 65504.f));
}

__device__ __forceinline__ float dot8(const uint4& a, const uint4& b) {
  const half2* x = reinterpret_cast<const half2*>(&a);
  const half2* y = reinterpret_cast<const half2*>(&b);
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fx = __half22float2(x[i]);
    float2 fy = __half22float2(y[i]);
    s = fmaf(fx.x, fy.x, s);
    s = fmaf(fx.y, fy.y, s);
  }
  return s;
}

// weights are read once per step: stream them past L1
__device__ __forceinline__ uint4 ld_stream(const void* p) {
  uint4 r;
  // not volatile: lets the compiler hoist several loads ahead of the math
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

// ---------------------------------------------------------------- embed / norm

__global__ void embed_kernel(const int* tokens, const half* table, float* x, int D) {
  int t = blockIdx.x;
  const half* row = table + (size_t)tokens[t] * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) x[(size_t)t * D + d] = __half2float(row[d]);
}

void embed(const int* tokens, const half* table, float* x, int T, int D, cudaStream_t s) {
  embed_kernel<<<T, 256, 0, s>>>(tokens, table, x, D);
}

// warp holds 32 consecutive values of one row: emit int8 block + (scale, sum)
__device__ __forceinline__ void quant_block(float v, int8_t* q, float2* s, int lane) {
  float amax = warp_max(fabsf(v));
  float d = amax / 127.f;
  int qi = amax > 0.f ? __float2int_rn(v / d) : 0;
  *q = (int8_t)qi;
  float sum = warp_sum((float)qi);
  if (lane == 0) *s = make_float2(d, sum);
}

__global__ void add_rmsnorm_kernel(float* x, const half* delta, const float* w, half* out, int D, float eps,
                                   const int* rows, ActQ aq) {
  int r = blockIdx.x;
  int src = rows ? rows[r] : r;
  float* xr = x + (size_t)src * D;
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float v = xr[i];
    if (delta) {
      v += __half2float(delta[(size_t)src * D + i]);
      xr[i] = v;
    }
    ss += v * v;
  }
  __shared__ float red[32];
  ss = warp_sum(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    v = warp_sum(v);
    if (threadIdx.x == 0) red[0] = rsqrtf(v / D + eps);
  }
  __syncthreads();
  float inv = red[0];
  const int lane = threadIdx.x & 31;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {  // blockDim multiple of 32, D of 32
    half h = from_float<half>(xr[i] * inv * w[i]);
    out[(size_t)r * D + i] = h;
    if (aq.q) quant_block(__half2float(h), aq.q + (size_t)r * D + i, aq.s + (size_t)r * (D / 32) + i / 32, lane);
  }
}

void add_rmsnorm(float* x, const half* delta, const float* w, half* out, int T, int D, float eps, const int* rows,
                 cudaStream_t s, ActQ aq) {
  add_rmsnorm_kernel<<<T, 256, 0, s>>>(x, delta, w, out, D, eps, rows, aq);
}

// ---------------------------------------------------------------- GEMV (few rows)
// One warp per output feature n; each warp reads its weight row once and
// applies it to all T (<= 8) activation rows, so batched decode costs about
// the same weight traffic as a single sequence.

constexpr int kGemvWarps = 8;

template <int T, typename OutT>
__global__ void __launch_bounds__(kGemvWarps * 32) gemv_f16(const half* __restrict__ X, const half* __restrict__ W,
                                                            OutT* __restrict__ Y, int N, int K, int nrows) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int n = blockIdx.x * kGemvWarps + warp;
  if (n >= N) return;
  const half* w = W + (size_t)n * K;
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll 4
  for (int k = lane * 8; k < K; k += 256) {
    uint4 wv = ld_stream(w + k);
#pragma unroll
    for (int t = 0; t < T; ++t)
      if (t < nrows) acc[t] += dot8(wv, __ldg(reinterpret_cast<const uint4*>(X + (size_t)t * K + k)));
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    float v = warp_sum(acc[t]);
    if (lane == 0 && t < nrows) Y[(size_t)t * N + n] = from_float<OutT>(v);
  }
}

// Quantised weights: activations are first quantised to int8 in blocks of
// 32 (scale d, plus the block sum for the Q4 zero point), then dot products
// run on __dp4a (4 int8 MACs per instruction), like llama.cpp's mmvq path.
__global__ void quantize_act_kernel(const half* __restrict__ X, int8_t* __restrict__ xq, float2* __restrict__ xs,
                                    int K) {
  const int t = blockIdx.y;
  const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (blk * 32 >= K) return;
  float v = __half2float(X[(size_t)t * K + blk * 32 + lane]);
  float amax = warp_max(fabsf(v));
  float d = amax / 127.f;
  int q = amax > 0.f ? __float2int_rn(v / d) : 0;
  xq[(size_t)t * K + blk * 32 + lane] = (int8_t)q;
  float sum = warp_sum((float)q);
  if (lane == 0) xs[(size_t)t * (K / 32) + blk] = make_float2(d, sum);
}

template <int T, typename OutT>
__global__ void __launch_bounds__(kGemvWarps * 32) gemv_int8(const int8_t* __restrict__ xq, const float2* __restrict__ xs,
                                                             const int8_t* __restrict__ Wq, const float* __restrict__ S,
                                                             OutT* __restrict__ Y, int N, int K, int nrows) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int n = blockIdx.x * kGemvWarps + warp;
  if (n >= N) return;
  const int G = K / 32;
  const int8_t* w = Wq + (size_t)n * K;
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll 2
  for (int g = lane; g < G; g += 32) {
    uint4 w0 = ld_stream(w + g * 32), w1 = ld_stream(w + g * 32 + 16);
    const int* wa = reinterpret_cast<const int*>(&w0);
    const int* wb = reinterpret_cast<const int*>(&w1);
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t >= nrows) break;
      const uint4* xp = reinterpret_cast<const uint4*>(xq + (size_t)t * K + g * 32);
      uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
      const int* xa = reinterpret_cast<const int*>(&x0);
      const int* xb = reinterpret_cast<const int*>(&x1);
      int dot = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        dot = __dp4a(wa[i], xa[i], dot);
        dot = __dp4a(wb[i], xb[i], dot);
      }
      acc[t] = fmaf(xs[(size_t)t * G + g].x, (float)dot, acc[t]);
    }
  }
  float sc = S[n];
#pragma unroll
  for (int t = 0; t < T; ++t) {
    float v = warp_sum(acc[t]);
    if (lane == 0 && t < nrows) Y[(size_t)t * N + n] = from_float<OutT>(v * sc);
  }
}

template <int T, typename OutT>
__global__ void __launch_bounds__(kGemvWarps * 32) gemv_q4(const int8_t* __restrict__ xq, const float2* __restrict__ xs,
                                                           const uint8_t* __restrict__ Wq, const half* __restrict__ S,
                                                           OutT* __restrict__ Y, int N, int K, int nrows) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int n = blockIdx.x * kGemvWarps + warp;
  if (n >= N) return;
  const int G = K / 32;
  const uint8_t* w = Wq + (size_t)n * (K / 2);
  const half* sc = S + (size_t)n * G;
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll 2
  for (int g = lane; g < G; g += 32) {
    uint4 qv = ld_stream(w + g * 16);
    float d = __half2float(sc[g]);
    const unsigned* qw = reinterpret_cast<const unsigned*>(&qv);
    int lo[4], hi[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      lo[i] = (int)(qw[i] & 0x0F0F0F0Fu);         // k = 4i .. 4i+3
      hi[i] = (int)((qw[i] >> 4) & 0x0F0F0F0Fu);  // k = 16+4i .. 16+4i+3
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t >= nrows) break;
      const uint4* xp = reinterpret_cast<const uint4*>(xq + (size_t)t * K + g * 32);
      uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
      const int* xa = reinterpret_cast<const int*>(&x0);
      const int* xb = reinterpret_cast<const int*>(&x1);
      int dot = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        dot = __dp4a(lo[i], xa[i], dot);
        dot = __dp4a(hi[i], xb[i], dot);
      }
      float2 s = xs[(size_t)t * G + g];
      // sum (q - 8) * x = dot - 8 * sum(x)
      acc[t] = fmaf(d * s.x, (float)dot - 8.f * s.y, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    float v = warp_sum(acc[t]);
    if (lane == 0 && t < nrows) Y[(size_t)t * N + n] = from_float<OutT>(v);
  }
}

// activation scratch for the quantised GEMV: [8][K] int8 + [8][K/32] float2
template <int T, typename OutT>
static void gemv_launch(const half* X, const DevWeight& W, OutT* Y, void* xbuf, ActQ aq, int nrows, cudaStream_t s) {
  dim3 grid((W.N + kGemvWarps - 1) / kGemvWarps);
  if (W.type == 0) {
    gemv_f16<T, OutT><<<grid, kGemvWarps * 32, 0, s>>>(X, W.f16, Y, W.N, W.K, nrows);
    return;
  }
  int8_t* xq = aq.q;
  float2* xs = aq.s;
  if (!xq) {
    xq = reinterpret_cast<int8_t*>(xbuf);
    xs = reinterpret_cast<float2*>(xq + (size_t)kGemvMaxRows * W.K);
    dim3 qgrid((W.K / 32 + 7) / 8, nrows);
    quantize_act_kernel<<<qgrid, 256, 0, s>>>(X, xq, xs, W.K);
  }
  if (W.type == 1) gemv_int8<T, OutT><<<grid, kGemvWarps * 32, 0, s>>>(xq, xs, W.q8, W.s8, Y, W.N, W.K, nrows);
  else gemv_q4<T, OutT><<<grid, kGemvWarps * 32, 0, s>>>(xq, xs, W.q4, W.s4, Y, W.N, W.K, nrows);
}

template <typename OutT>
static void gemv_dispatch(const half* X, const DevWeight& W, OutT* Y, int T, void* xbuf, ActQ aq, cudaStream_t s) {
  // exact templates up to 8 rows, then 12 / 16 with a runtime row guard
  switch (T) {
    case 1: gemv_launch<1>(X, W, Y, xbuf, aq, T, s); break;
    case 2: gemv_launch<2>(X, W, Y, xbuf, aq, T, s); break;
    case 3: gemv_launch<3>(X, W, Y, xbuf, aq, T, s); break;
    case 4: gemv_launch<4>(X, W, Y, xbuf, aq, T, s); break;
    case 5: gemv_launch<5>(X, W, Y, xbuf, aq, T, s); break;
    case 6: gemv_launch<6>(X, W, Y, xbuf, aq, T, s); break;
    case 7: gemv_launch<7>(X, W, Y, xbuf, aq, T, s); break;
    case 8: gemv_launch<8>(X, W, Y, xbuf, aq, T, s); break;
    default:
      if (T <= 12) gemv_launch<12>(X, W, Y, xbuf, aq, T, s);
      else gemv_launch<16>(X, W, Y, xbuf, aq, T, s);
  }
}

// ---------------------------------------------------------------- tensor-core GEMM
// Y[M][N] = X[M][K] * W[N][K]^T (prefill). Block tile BM x BN, K step 32,
// cp.async double buffering into padded shared memory (conflict-free for
// ldmatrix), mma.sync m16n8k16 with fp32 (or fp16-within-a-tile) accumulation.

__device__ __forceinline__ void ldmatrix_x4(unsigned* r, const half* p) {
  unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_h(unsigned* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned as_u32(half2 h) { return *reinterpret_cast<unsigned*>(&h); }
__device__ __forceinline__ half2 as_h2(unsigned u) { return *reinterpret_cast<half2*>(&u); }

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  int n = valid ? 16 : 0;  // 0 -> zero fill
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
constexpr int kStages = 2;
constexpr int kAccFlush = 1;  // K tiles (of 32) summed in fp16 before flushing to fp32

// WQ: weight format (0 f16 via cp.async; 1 int8 / 2 q4 are fetched to
// registers one K step ahead and dequantised into shared memory, so no
// fp16 copy of the weights is ever written to global memory).
template <int BM, int BN, int WM, int WN, int WQ, bool ACC16, typename OutT>
__global__ void __launch_bounds__(WM* WN * 32) gemm_tc(const half* __restrict__ X, DevWeight Wd,
                                                       OutT* __restrict__ Y, int M, int N, int K) {
  constexpr int BK = 32, LDS = BK + 8, NT = WM * WN * 32;
  // int8: two 16-byte chunks per weight row and K step; q4: one (= one group)
  constexpr int BCH = WQ == 1 ? (BN * 2 + NT - 1) / NT : (BN + NT - 1) / NT;
  constexpr int NB = WQ == 0 ? 0 : BCH;  // register chunks actually used
  const half* W = Wd.f16;
  constexpr int WTM = BM / WM, WTN = BN / WN;
  // kStages-deep ring of (A, B) tiles in dynamic shared memory
  extern __shared__ __align__(128) unsigned char tc_smem[];
  half* As_base = reinterpret_cast<half*>(tc_smem);
  half* Bs_base = As_base + kStages * BM * LDS;
  auto As = [&](int buf) { return As_base + buf * BM * LDS; };
  auto Bs = [&](int buf) { return Bs_base + buf * BN * LDS; };

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp / WN, wn = warp % WN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

  auto load = [&](int buf, int k0) {
    for (int c = tid; c < BM * 4; c += NT) {
      int r = c >> 2, cc = (c & 3) * 8;
      bool ok = m0 + r < M;
      cp_async16(As(buf) + r * LDS + cc, ok ? X + (size_t)(m0 + r) * K + k0 + cc : X, ok);
    }
    if (WQ == 0)
      for (int c = tid; c < BN * 4; c += NT) {
        int r = c >> 2, cc = (c & 3) * 8;
        bool ok = n0 + r < N;
        cp_async16(Bs(buf) + r * LDS + cc, ok ? W + (size_t)(n0 + r) * K + k0 + cc : W, ok);
      }
  };
  uint4 breg[BCH > 0 ? BCH : 1];
  float bsc[BCH > 0 ? BCH : 1];
  auto fetch_b = [&](int k0) {  // global -> registers
#pragma unroll
    for (int i = 0; i < NB; ++i) {
      int c = tid + i * NT;
      breg[i] = make_uint4(0, 0, 0, 0);
      bsc[i] = 0.f;
      if (WQ == 1 && c < BN * 2) {
        int r = c >> 1, n = n0 + r;
        if (n < N) {
          breg[i] = *reinterpret_cast<const uint4*>(Wd.q8 + (size_t)n * K + k0 + (c & 1) * 16);
          bsc[i] = Wd.s8[n];
        }
      } else if (WQ == 2 && c < BN) {
        int n = n0 + c;
        if (n < N) {
          breg[i] = *reinterpret_cast<const uint4*>(Wd.q4 + (size_t)n * (K / 2) + (k0 / 32) * 16);
          bsc[i] = __half2float(Wd.s4[(size_t)n * (K / 32) + k0 / 32]);
        }
      }
    }
  };
  auto store_b = [&](int buf) {  // registers -> dequantised fp16 tile
#pragma unroll
    for (int i = 0; i < NB; ++i) {
      int c = tid + i * NT;
      if (WQ == 1 && c < BN * 2) {
        const int8_t* q = reinterpret_cast<const int8_t*>(&breg[i]);
        half* dst = Bs(buf) + (c >> 1) * LDS + (c & 1) * 16;
#pragma unroll
        for (int j = 0; j < 16; j += 2)
          *reinterpret_cast<half2*>(dst + j) = __floats2half2_rn(q[j] * bsc[i], q[j + 1] * bsc[i]);
      } else if (WQ == 2 && c < BN) {
        const uint8_t* q = reinterpret_cast<const uint8_t*>(&breg[i]);
        half* dst = Bs(buf) + c * LDS;
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
          *reinterpret_cast<half2*>(dst + j) =
              __floats2half2_rn(((q[j] & 15) - 8) * bsc[i], ((q[j + 1] & 15) - 8) * bsc[i]);
          *reinterpret_cast<half2*>(dst + 16 + j) =
              __floats2half2_rn(((q[j] >> 4) - 8) * bsc[i], ((q[j + 1] >> 4) - 8) * bsc[i]);
        }
      }
    }
  };

  // ---- compute: ldmatrix + mma.sync m16n8k16. With ACC16 the MMAs of one
  // 32-wide K tile accumulate in fp16 (2x tensor throughput on GeForce
  // parts) and are flushed into fp32 accumulators after every tile, so an
  // fp16 partial never sums more than 32 products.
  constexpr int MT = WTM / 16, NTL = WTN / 8;
  float c[MT][NTL][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NTL; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) c[i][j][e] = 0.f;

  // Pipeline: tiles kt+1 .. kt+kStages-1 are in flight (cp.async) while tile
  // kt is multiplied; one barrier per K tile. Quantised B tiles are fetched
  // to registers one tile ahead and dequantised into the next buffer.
  const int KT = K / BK;
#pragma unroll
  for (int st = 0; st < kStages - 1; ++st) {
    if (st < KT) load(st, st * BK);
    cp_async_commit();
  }
  fetch_b(0);
  store_b(0);
  unsigned c16[MT][NTL][2];
  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<kStages - 2>();
    __syncthreads();
    {
      const int nt = kt + kStages - 1;
      if (nt < KT) load(nt % kStages, nt * BK);
      cp_async_commit();
      if (kt + 1 < KT) fetch_b((kt + 1) * BK);  // in flight while this tile's MMAs run
    }
    const half* a = As(kt % kStages);
    const half* b = Bs(kt % kStages);
    if (ACC16 && kt % kAccFlush == 0) {
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NTL; ++j) c16[i][j][0] = c16[i][j][1] = 0u;
    }
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      unsigned af[MT][4], bf[NTL][2];
#pragma unroll
      for (int i = 0; i < MT; ++i)
        ldmatrix_x4(af[i], a + (wm * WTM + i * 16 + (lane & 15)) * LDS + kk + (lane >> 4) * 8);
#pragma unroll
      for (int j = 0; j < NTL; j += 2) {
        unsigned r[4];
        ldmatrix_x4(r, b + (wn * WTN + j * 8 + (lane & 7) + (lane >> 4) * 8) * LDS + kk + ((lane >> 3) & 1) * 8);
        bf[j][0] = r[0];
        bf[j][1] = r[1];
        bf[j + 1][0] = r[2];
        bf[j + 1][1] = r[3];
      }
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NTL; ++j) {
          if (ACC16) mma16816_h(c16[i][j], af[i], bf[j][0], bf[j][1]);
          else mma16816(c[i][j], af[i], bf[j][0], bf[j][1]);
        }
    }
    if (ACC16 && (kt % kAccFlush == kAccFlush - 1 || kt == KT - 1)) {
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NTL; ++j) {
          float2 lo = __half22float2(as_h2(c16[i][j][0])), hi = __half22float2(as_h2(c16[i][j][1]));
          c[i][j][0] += lo.x;
          c[i][j][1] += lo.y;
          c[i][j][2] += hi.x;
          c[i][j][3] += hi.y;
        }
    }
    if (kt + 1 < KT) store_b((kt + 1) % kStages);  // read next iteration, after its barrier
  }

  // C fragment: (row g, cols 2q, 2q+1) and (row g + 8, same cols)
  const int g = lane >> 2, q = lane & 3;
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NTL; ++j) {
      const int col = n0 + wn * WTN + j * 8 + 2 * q;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = m0 + wm * WTM + i * 16 + g + h * 8;
        if (row >= M) continue;
        if (col < N) Y[(size_t)row * N + col] = from_float<OutT>(c[i][j][2 * h]);
        if (col + 1 < N) Y[(size_t)row * N + col + 1] = from_float<OutT>(c[i][j][2 * h + 1]);
      }
    }
}

template <int WQ, bool ACC16, typename OutT>
static void gemm_tc_launch_t(const half* X, const DevWeight& W, OutT* Y, int M, cudaStream_t s) {
  int N = W.N, K = W.K;
  if (M > 64) {
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    constexpr size_t smem = (size_t)kStages * (128 + 128) * 40 * 2;
    static bool attr = false;
    if (!attr) {
      CUDA_CHECK(cudaFuncSetAttribute(gemm_tc<128, 128, 2, 4, WQ, ACC16, OutT>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
      attr = true;
    }
    gemm_tc<128, 128, 2, 4, WQ, ACC16, OutT><<<grid, 256, smem, s>>>(X, W, Y, M, N, K);
  } else {
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    constexpr size_t smem = (size_t)kStages * (64 + 64) * 40 * 2;
    gemm_tc<64, 64, 2, 2, WQ, ACC16, OutT><<<grid, 128, smem, s>>>(X, W, Y, M, N, K);
  }
}

// fp16 accumulation inside each K tile: on by default, LIE_GEMM_ACC32=1 turns it off
static bool gemm_acc16() {
  static const bool on = !(getenv("LIE_GEMM_ACC32") && atoi(getenv("LIE_GEMM_ACC32")));
  return on;
}

template <typename OutT>
static void gemm_tc_launch(const half* X, const DevWeight& W, OutT* Y, int M, cudaStream_t s) {
  const bool h = gemm_acc16();
  if (W.type == 0) h ? gemm_tc_launch_t<0, true>(X, W, Y, M, s) : gemm_tc_launch_t<0, false>(X, W, Y, M, s);
  else if (W.type == 1) h ? gemm_tc_launch_t<1, true>(X, W, Y, M, s) : gemm_tc_launch_t<1, false>(X, W, Y, M, s);
  else h ? gemm_tc_launch_t<2, true>(X, W, Y, M, s) : gemm_tc_launch_t<2, false>(X, W, Y, M, s);
}

__global__ void dequant_int8_kernel(const int8_t* q, const float* s, half* out, int N, int K) {
  size_t total = (size_t)N * K;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x)
    out[i] = __float2half((float)q[i] * s[i / K]);
}

__global__ void dequant_q4_kernel(const uint8_t* q, const half* s, half* out, int N, int K) {
  size_t total = (size_t)N * K / 2;  // one byte -> two weights (k and k + 16 of its group)
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    size_t grp = i / 16, j = i % 16;  // global group index (row-major), byte in group
    float d = __half2float(s[grp]);
    uint8_t b = q[i];
    out[grp * 32 + j] = __float2half(((int)(b & 15) - 8) * d);
    out[grp * 32 + j + 16] = __float2half(((int)(b >> 4) - 8) * d);
  }
}

void dequant_to_f16(const DevWeight& W, half* out, cudaStream_t s) {
  if (W.type == 1) dequant_int8_kernel<<<1024, 256, 0, s>>>(W.q8, W.s8, out, W.N, W.K);
  else if (W.type == 2) dequant_q4_kernel<<<1024, 256, 0, s>>>(W.q4, W.s4, out, W.N, W.K);
}

// ---------------------------------------------------------------- skinny tensor-core GEMM (2..16 rows)
// Batched decode: Y[T][N] = X[T][K] W^T with T <= 16. A block owns 16 weight
// rows and its warps split K. Each warp runs mma.sync.m16n8k16 (weights =
// A, 16 rows; tokens = B, 8 per n-tile) with fragments loaded straight from
// global memory into registers: no shared-memory staging, no ldmatrix.
//
// The trick is a K permutation. Inside a 64-wide K chunk, lane (g, q)
// (g = lane / 4, q = lane % 4) owns the 16 consecutive k at q * 16. The
// m16n8k16 layout wants lane q to hold logical columns {2q, 2q+1, 2q+8,
// 2q+9} of each 16-wide step; for step j we feed it physical k
// q*16 + 4j + {0,1,2,3}. The dot product does not care about the order of k
// as long as A (weights) and B (activations) use the same one, and now
// every lane does contiguous 16-byte loads: 4 lanes cover 64 contiguous k
// of a row, i.e. full 128-byte lines for fp16.
//
// int8 / q4 weights are turned into fp16 pairs in registers with the
// "magic number" trick (0x64XX as half = 1024 + XX) and one HSUB2 / HFMA2,
// exact for int8 and identical to the q4 dequantisation elsewhere.

constexpr int kSkWarps = 4, kSkStep = 64;


// raw weight bytes of one row for one 64-chunk, per lane
template <int WQ>
struct SkRaw {
  uint4 v[WQ == 0 ? 2 : 1];  // f16: 16 halves; int8: 16 bytes; q4: the 16 bytes of the group
  half d;                    // q4 group scale
};

template <int WQ>
__device__ __forceinline__ void sk_fetch(SkRaw<WQ>& r, const DevWeight& W, int n, int K, int k) {
  if (WQ == 0) {
    const half* p = W.f16 + (size_t)n * K + k;
    r.v[0] = ld_stream(p);
    r.v[1] = ld_stream(p + 8);
  } else if (WQ == 1) {
    r.v[0] = ld_stream(W.q8 + (size_t)n * K + k);
  } else {
    r.v[0] = ld_stream(W.q4 + (size_t)n * (K / 2) + (k / 32) * 16);
    r.d = W.s4[(size_t)n * (K / 32) + k / 32];
  }
}

// -> 8 half2 words (physical k pairs 0..15 of the lane's chunk)
template <int WQ>
__device__ __forceinline__ void sk_unpack(const SkRaw<WQ>& r, unsigned* w, bool hi_nibbles) {
  if (WQ == 0) {
    const unsigned* u = reinterpret_cast<const unsigned*>(r.v);
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = u[i];
  } else if (WQ == 1) {
    const unsigned* u = reinterpret_cast<const unsigned*>(r.v);
    const half2 bias = __floats2half2_rn(1152.f, 1152.f);  // 1024 + 128
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      unsigned x = u[i] ^ 0x80808080u;  // int8 -> uint8 (+128)
      w[2 * i] = as_u32(__hsub2(as_h2(__byte_perm(x, 0x64646464u, 0x5140)), bias));
      w[2 * i + 1] = as_u32(__hsub2(as_h2(__byte_perm(x, 0x64646464u, 0x7362)), bias));
    }
  } else {
    const unsigned* u = reinterpret_cast<const unsigned*>(r.v);
    const half2 d2 = __half2half2(r.d);
    const half2 bias = __floats2half2_rn(1032.f, 1032.f);  // 1024 + 8
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      unsigned x = hi_nibbles ? (u[i] >> 4) & 0x0F0F0F0Fu : u[i] & 0x0F0F0F0Fu;
      w[2 * i] = as_u32(__hmul2(__hsub2(as_h2(__byte_perm(x, 0x64646464u, 0x5140)), bias), d2));
      w[2 * i + 1] = as_u32(__hmul2(__hsub2(as_h2(__byte_perm(x, 0x64646464u, 0x7362)), bias), d2));
    }
  }
}

template <int WQ, int NT, typename OutT>
__global__ void __launch_bounds__(kSkWarps * 32) gemm_skinny(const half* __restrict__ X, DevWeight Wd,
                                                              OutT* __restrict__ Y, int N, int K, int T) {
  __shared__ float red[kSkWarps][16][17];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, q = lane & 3;
  const int n0 = blockIdx.x * 16;
  const bool hi = q & 1;  // q4: odd lanes take the high nibbles of the group

  float c[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i) c[t][i] = 0.f;

  SkRaw<WQ> ra, rb, na, nb;  // rows g and g + 8, current and next chunk
  uint4 x[NT][2], nx[NT][2];
  auto fetch = [&](int kb, SkRaw<WQ>& a, SkRaw<WQ>& b, uint4 (&xx)[NT][2]) {
    const int k = kb + q * 16;
    sk_fetch<WQ>(a, Wd, n0 + g, K, k);
    sk_fetch<WQ>(b, Wd, n0 + g + 8, K, k);
#pragma unroll
    for (int t = 0; t < NT; ++t) {  // token rows >= T are don't-care columns
      const uint4* p = reinterpret_cast<const uint4*>(X + (size_t)(t * 8 + g) * K + k);
      xx[t][0] = __ldg(p);
      xx[t][1] = __ldg(p + 1);
    }
  };

  int kb = warp * kSkStep;
  if (kb < K) fetch(kb, ra, rb, x);
  for (; kb < K; kb += kSkWarps * kSkStep) {
    const int nk = kb + kSkWarps * kSkStep;
    if (nk < K) fetch(nk, na, nb, nx);  // next chunk in flight during the MMAs
    unsigned wa[8], wb[8];
    sk_unpack<WQ>(ra, wa, hi);
    sk_unpack<WQ>(rb, wb, hi);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned a[4] = {wa[2 * j], wb[2 * j], wa[2 * j + 1], wb[2 * j + 1]};
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const unsigned* xu = reinterpret_cast<const unsigned*>(x[t]);
        mma16816(c[t], a, xu[2 * j], xu[2 * j + 1]);
      }
    }
    ra = na;
    rb = nb;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      x[t][0] = nx[t][0];
      x[t][1] = nx[t][1];
    }
  }
  // C fragment: c0,c1 = (row g, token 2q+{0,1}), c2,c3 = (row g+8, same tokens)
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    red[warp][g][t * 8 + 2 * q] = c[t][0];
    red[warp][g][t * 8 + 2 * q + 1] = c[t][1];
    red[warp][g + 8][t * 8 + 2 * q] = c[t][2];
    red[warp][g + 8][t * 8 + 2 * q + 1] = c[t][3];
  }
  __syncthreads();
  for (int e = threadIdx.x; e < 16 * NT * 8; e += blockDim.x) {
    int rr = e / (NT * 8), t = e % (NT * 8);
    if (t >= T) continue;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < kSkWarps; ++w) v += red[w][rr][t];
    if (WQ == 1) v *= Wd.s8[n0 + rr];
    Y[(size_t)t * N + n0 + rr] = from_float<OutT>(v);
  }
}

template <int WQ, typename OutT>
static void gemm_skinny_t(const half* X, const DevWeight& W, OutT* Y, int T, cudaStream_t s) {
  dim3 grid(W.N / 16);
  if (T <= 8) gemm_skinny<WQ, 1, OutT><<<grid, kSkWarps * 32, 0, s>>>(X, W, Y, W.N, W.K, T);
  else gemm_skinny<WQ, 2, OutT><<<grid, kSkWarps * 32, 0, s>>>(X, W, Y, W.N, W.K, T);
}

template <typename OutT>
static void gemm_skinny_launch(const half* X, const DevWeight& W, OutT* Y, int T, cudaStream_t s) {
  if (W.type == 0) gemm_skinny_t<0>(X, W, Y, T, s);
  else if (W.type == 1) gemm_skinny_t<1>(X, W, Y, T, s);
  else gemm_skinny_t<2>(X, W, Y, T, s);
}

static int g_gemm_path = 0;

// Rows up to which the CUDA-core GEMV beats the mma.sync skinny kernel
// (measured on an RTX 5060 Laptop: q4's dp4a GEMV wins up to 4 rows).
int gemv_auto_rows(int wtype) {
  static const char* env = getenv("LIE_GEMV_MAX_ROWS");
  if (env) return atoi(env);
  return wtype == 2 ? 4 : wtype == 1 ? 1 : 2;
}
void set_gemm_path(int p) { g_gemm_path = p; }

template <typename OutT>
static void gemm_impl(const half* X, const DevWeight& W, OutT* Y, int T, half* scratch, cudaStream_t s, ActQ aq) {
  // path: 1 = CUDA-core GEMV, 2 = tiled tensor cores, 3 = skinny tensor cores.
  // Auto: GEMV for very few rows, skinny MMA up to 16 rows, big tiles above.
  const int gemv_max = gemv_auto_rows(W.type);
  if (g_gemm_path == 3 || (g_gemm_path == 0 && T > gemv_max && T <= kSkinnyMaxRows && W.N % 16 == 0 &&
                           W.K % kSkStep == 0)) {
    gemm_skinny_launch(X, W, Y, T, s);
    return;
  }
  bool use_gemv = g_gemm_path == 1 || (g_gemm_path == 0 && T <= gemv_max);
  if (use_gemv) {
    for (int t0 = 0; t0 < T; t0 += kGemvMaxRows) {
      ActQ a = aq;
      if (a.q) {
        a.q += (size_t)t0 * W.K;
        a.s += (size_t)t0 * (W.K / 32);
      }
      gemv_dispatch(X + (size_t)t0 * W.K, W, Y + (size_t)t0 * W.N, std::min(kGemvMaxRows, T - t0), scratch, a, s);
    }
    return;
  }
  gemm_tc_launch(X, W, Y, T, s);
}

void gemm(const half* X, const DevWeight& W, half* Y, int T, half* scratch, cudaStream_t s, ActQ aq) {
  gemm_impl(X, W, Y, T, scratch, s, aq);
}
void gemm(const half* X, const DevWeight& W, float* Y, int T, half* scratch, cudaStream_t s, ActQ aq) {
  gemm_impl(X, W, Y, T, scratch, s, aq);
}

// ---------------------------------------------------------------- RoPE + KV store

__global__ void rope_store_kv_kernel(half* qkv, const float2* cs, const int* slots, const int* pos, half* kc,
                                     half* vc, int n_heads, int n_kv, int hd, int max_ctx) {
  const int t = blockIdx.x;
  const int half_d = hd / 2, QD = n_heads * hd, KVD = n_kv * hd;
  const int stride = QD + 2 * KVD;
  half* row = qkv + (size_t)t * stride;
  const int p = pos[t];
  const float2* c = cs + (size_t)p * half_d;
  const size_t cache_off = ((size_t)slots[t] * max_ctx + p) * KVD;
  const int pairs = (n_heads + n_kv) * half_d;
  for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
    int h = i / half_d, j = i % half_d;
    float2 r = c[j];  // (cos, sin)
    half* base = h < n_heads ? row + h * hd : row + QD + (h - n_heads) * hd;
    float a = __half2float(base[j]), b = __half2float(base[j + half_d]);
    half na = __float2half(a * r.x - b * r.y), nb = __float2half(b * r.x + a * r.y);
    if (h < n_heads) {
      base[j] = na;
      base[j + half_d] = nb;
    } else {
      half* kd = kc + cache_off + (h - n_heads) * hd;
      kd[j] = na;
      kd[j + half_d] = nb;
    }
  }
  for (int i = threadIdx.x; i < KVD; i += blockDim.x) vc[cache_off + i] = row[QD + KVD + i];
}

void rope_store_kv(half* qkv, const float2* cs, const int* slots, const int* pos, half* kc, half* vc, int T,
                   int n_heads, int n_kv, int hd, int max_ctx, cudaStream_t s) {
  rope_store_kv_kernel<<<T, 256, 0, s>>>(qkv, cs, slots, pos, kc, vc, n_heads, n_kv, hd, max_ctx);
}

// ---------------------------------------------------------------- attention
// Block = (tile of <= 8 query rows, kv head, kv split). One warp per query
// head sharing that kv head (GQA), so each K/V tile loaded to shared memory
// serves all of them. Scores never leave registers: running max / sum per
// row (online softmax), output accumulated in registers, one pass over KV.

constexpr int kKvTile = 32;

template <int HD>
__global__ void attn_kernel(const half* __restrict__ q, int q_stride, const half* __restrict__ kc,
                            const half* __restrict__ vc, const AttnTile* __restrict__ tiles, half* __restrict__ out,
                            int n_heads, int n_kv, int max_ctx, float scale_log2, float* ws_o,
                            float* ws_ml, int T) {
  constexpr int DPL = HD / 32;  // dims per lane in the output
  constexpr int KP = HD + 2;    // padded K row (conflict-free lane-per-row reads)
  extern __shared__ float qs[];  // [group][kAttnRows][HD]
  __shared__ __align__(16) half Ks[kKvTile * KP];
  __shared__ __align__(16) half Vs[kKvTile * HD];

  const AttnTile tile = tiles[blockIdx.x];
  const int kvh = blockIdx.y, split = blockIdx.z, splits = gridDim.z;
  const int group = n_heads / n_kv;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = kvh * group + warp;
  const int KVD = n_kv * HD;
  const int kv_len = tile.pos0 + tile.n;
  // per-tile split size (multiple of the KV tile) so captured graphs stay
  // valid as sequences grow
  const int chunk = ((kv_len + splits - 1) / splits + kKvTile - 1) / kKvTile * kKvTile;
  const int start = split * chunk;
  const int end = min(kv_len, start + chunk);

  float* myq = qs + warp * kAttnRows * HD;
  for (int r = 0; r < tile.n; ++r)
    for (int d = lane; d < HD; d += 32)
      myq[r * HD + d] = __half2float(q[(size_t)(tile.row0 + r) * q_stride + h * HD + d]) * scale_log2;

  float m[kAttnRows], l[kAttnRows], acc[kAttnRows][DPL];
#pragma unroll
  for (int r = 0; r < kAttnRows; ++r) {
    m[r] = -INFINITY;
    l[r] = 0.f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) acc[r][i] = 0.f;
  }

  const half* kbase = kc + (size_t)tile.slot * max_ctx * KVD + kvh * HD;
  const half* vbase = vc + (size_t)tile.slot * max_ctx * KVD + kvh * HD;
  for (int j0 = start; j0 < end; j0 += kKvTile) {
    __syncthreads();
    for (int i = threadIdx.x; i < kKvTile * HD / 2; i += blockDim.x) {
      int jr = i / (HD / 2), d = (i % (HD / 2)) * 2;
      half2 kv = __float2half2_rn(0.f), vv = kv;
      if (j0 + jr < end) {
        kv = *reinterpret_cast<const half2*>(kbase + (size_t)(j0 + jr) * KVD + d);
        vv = *reinterpret_cast<const half2*>(vbase + (size_t)(j0 + jr) * KVD + d);
      }
      *reinterpret_cast<half2*>(&Ks[jr * KP + d]) = kv;
      *reinterpret_cast<half2*>(&Vs[jr * HD + d]) = vv;
    }
    __syncthreads();
    const int j = j0 + lane;
#pragma unroll
    for (int r = 0; r < kAttnRows; ++r) {
      if (r >= tile.n) break;
      const float* qr = myq + r * HD;
      float sc = 0.f;
#pragma unroll
      for (int d = 0; d < HD; d += 2) {
        float2 kf = __half22float2(*reinterpret_cast<const half2*>(&Ks[lane * KP + d]));
        sc = fmaf(qr[d], kf.x, sc);
        sc = fmaf(qr[d + 1], kf.y, sc);
      }
      bool valid = j < end && j <= tile.pos0 + r;
      sc = valid ? sc : -INFINITY;
      float mnew = fmaxf(m[r], warp_max(sc));
      if (mnew == -INFINITY) continue;  // nothing visible yet for this row
      float p = valid ? exp2f(sc - mnew) : 0.f;
      float corr = exp2f(m[r] - mnew);
      l[r] = l[r] * corr + warp_sum(p);
#pragma unroll
      for (int i = 0; i < DPL; ++i) acc[r][i] *= corr;
#pragma unroll 8
      for (int jj = 0; jj < kKvTile; ++jj) {
        float pj = __shfl_sync(0xffffffff, p, jj);
        const half* vr = &Vs[jj * HD + lane * DPL];
#pragma unroll
        for (int i = 0; i < DPL; i += 2) {
          float2 vf = __half22float2(*reinterpret_cast<const half2*>(vr + i));
          acc[r][i] = fmaf(pj, vf.x, acc[r][i]);
          acc[r][i + 1] = fmaf(pj, vf.y, acc[r][i + 1]);
        }
      }
      m[r] = mnew;
    }
  }

#pragma unroll
  for (int r = 0; r < kAttnRows; ++r) {
    if (r >= tile.n) break;
    const int row = tile.row0 + r;
    if (splits == 1) {
      float inv = 1.f / l[r];
#pragma unroll
      for (int i = 0; i < DPL; ++i)
        out[(size_t)row * n_heads * HD + h * HD + lane * DPL + i] = __float2half(acc[r][i] * inv);
    } else {
      size_t base = ((size_t)split * T + row) * n_heads + h;
#pragma unroll
      for (int i = 0; i < DPL; ++i) ws_o[base * HD + lane * DPL + i] = acc[r][i];
      if (lane == 0) {
        ws_ml[base * 2] = m[r];
        ws_ml[base * 2 + 1] = l[r];
      }
    }
  }
}

// merge flash-decoding partials: one block per (row, head), one thread per dim
__global__ void attn_combine(const float* ws_o, const float* ws_ml, half* out, int T, int n_heads, int hd,
                             int splits) {
  int row = blockIdx.x / n_heads, h = blockIdx.x % n_heads, d = threadIdx.x;
  float M = -INFINITY;
  for (int s = 0; s < splits; ++s) M = fmaxf(M, ws_ml[(((size_t)s * T + row) * n_heads + h) * 2]);
  float L = 0.f, O = 0.f;
  for (int s = 0; s < splits; ++s) {
    size_t base = ((size_t)s * T + row) * n_heads + h;
    float ms = ws_ml[base * 2];
    if (ms == -INFINITY) continue;
    float w = exp2f(ms - M);
    L += ws_ml[base * 2 + 1] * w;
    O += ws_o[base * hd + d] * w;
  }
  out[(size_t)row * n_heads * hd + h * hd + d] = __float2half(O / L);
}

size_t attention_ws_floats(int T, int n_heads, int hd, int splits) {
  return (size_t)splits * T * n_heads * (hd + 2);
}

void attention(const half* q, int q_stride, const half* kc, const half* vc, const AttnTile* tiles, int n_tiles,
               half* out, int T, int n_heads, int n_kv, int hd, int max_ctx, int splits, int max_kv_len, float* ws,
               cudaStream_t s) {
  (void)max_kv_len;
  int group = n_heads / n_kv;
  dim3 grid(n_tiles, n_kv, splits);
  size_t smem = (size_t)group * kAttnRows * hd * sizeof(float);
  float scale_log2 = 1.4426950408889634f / sqrtf((float)hd);
  float* ws_o = ws;
  float* ws_ml = ws ? ws + (size_t)splits * T * n_heads * hd : nullptr;
  if (hd == 64) {
    static bool attr = false;
    if (!attr) {
      CUDA_CHECK(cudaFuncSetAttribute(attn_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
      attr = true;
    }
    attn_kernel<64><<<grid, group * 32, smem, s>>>(q, q_stride, kc, vc, tiles, out, n_heads, n_kv, max_ctx,
                                                   scale_log2, ws_o, ws_ml, T);
  } else if (hd == 128) {
    static bool attr = false;
    if (!attr) {
      CUDA_CHECK(cudaFuncSetAttribute(attn_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
      attr = true;
    }
    attn_kernel<128><<<grid, group * 32, smem, s>>>(q, q_stride, kc, vc, tiles, out, n_heads, n_kv, max_ctx,
                                                    scale_log2, ws_o, ws_ml, T);
  } else {
    fprintf(stderr, "attention: head_dim %d not supported\n", hd);
    abort();
  }
  if (splits > 1) attn_combine<<<T * n_heads, hd, 0, s>>>(ws_o, ws_ml, out, T, n_heads, hd, splits);
}

// ---------------------------------------------------------------- tensor-core attention (prefill)
// FlashAttention-2 for long query runs: block = (64 query rows of one
// sequence, one head), 4 warps x 16 rows; K/V stream through shared memory
// in 64-key tiles. Everything else lives in registers in mma.sync layouts:
//   S = Q K^T  : Q fragments loaded once (ldmatrix), K via ldmatrix
//   softmax    : each lane holds 2 rows x 16 keys of S; row max/sum need only
//                shuffles inside its quad; sums stay lane-local until the end
//   O += P V   : the S accumulator layout *is* the A-operand layout, so P is
//                just repacked to fp16 pairs; V via ldmatrix.trans
// No score, probability or partial output ever goes to shared memory.

constexpr int kFaRows = 64, kFaKeys = 64;

template <int HD>
constexpr size_t fa_smem_bytes() {
  return (size_t)(kFaRows + 2 * kFaKeys) * (HD + 8) * 2;  // Q, K, V tiles (padded rows)
}

__device__ __forceinline__ void ldmatrix_x4_trans(unsigned* r, const half* p) {
  unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

template <int HD>
__global__ void __launch_bounds__(128) attn_tc_kernel(const half* __restrict__ q, int q_stride,
                                                      const half* __restrict__ kc, const half* __restrict__ vc,
                                                      const AttnTile* __restrict__ tiles, half* __restrict__ out,
                                                      int n_heads, int n_kv, int max_ctx, float scale_log2) {
  constexpr int LD = HD + 8;            // padded row (halves): conflict-free ldmatrix
  constexpr int KS = HD / 16;           // k-steps of S = Q K^T
  constexpr int ON = HD / 8;            // n-tiles of O
  constexpr int SN = kFaKeys / 8;       // n-tiles of S (8 keys each)
  extern __shared__ __align__(128) unsigned char fa_smem[];
  half* Qs = reinterpret_cast<half*>(fa_smem);
  half* Ks = Qs + kFaRows * LD;
  half* Vs = Ks + kFaKeys * LD;

  const AttnTile tile = tiles[blockIdx.x];
  const int h = blockIdx.y, kvh = h / (n_heads / n_kv);
  const int KVD = n_kv * HD;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, qd = lane & 3;

  // Q tile, pre-scaled by log2(e)/sqrt(d) so the softmax can use exp2
  for (int i = tid; i < kFaRows * HD / 8; i += 128) {
    int r = i / (HD / 8), d = (i % (HD / 8)) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < tile.n) {
      uint4 raw = *reinterpret_cast<const uint4*>(q + (size_t)(tile.row0 + r) * q_stride + h * HD + d);
      half2* hp = reinterpret_cast<half2*>(&raw);
      const half2 sc = __float2half2_rn(scale_log2);
#pragma unroll
      for (int k = 0; k < 4; ++k) hp[k] = __hmul2(hp[k], sc);
      v = raw;
    }
    *reinterpret_cast<uint4*>(&Qs[r * LD + d]) = v;
  }
  __syncthreads();
  unsigned qf[KS][4];
#pragma unroll
  for (int k = 0; k < KS; ++k) ldmatrix_x4(qf[k], Qs + (warp * 16 + (lane & 15)) * LD + k * 16 + (lane >> 4) * 8);

  float o[ON][4];
#pragma unroll
  for (int j = 0; j < ON; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};  // rows g and g + 8

  const int r0 = warp * 16 + g;
  const int qpos[2] = {tile.pos0 + r0, tile.pos0 + r0 + 8};
  const bool rok[2] = {r0 < tile.n, r0 + 8 < tile.n};
  const int kv_len = tile.pos0 + tile.n;
  const int warp_last = tile.pos0 + min(warp * 16 + 15, tile.n - 1);  // last visible key for this warp
  const half* kbase = kc + (size_t)tile.slot * max_ctx * KVD + kvh * HD;
  const half* vbase = vc + (size_t)tile.slot * max_ctx * KVD + kvh * HD;

  for (int j0 = 0; j0 < kv_len; j0 += kFaKeys) {
    __syncthreads();  // previous K/V tile fully consumed
    for (int i = tid; i < kFaKeys * HD / 8; i += 128) {
      int r = i / (HD / 8), d = (i % (HD / 8)) * 8;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (j0 + r < kv_len) {
        kv = *reinterpret_cast<const uint4*>(kbase + (size_t)(j0 + r) * KVD + d);
        vv = *reinterpret_cast<const uint4*>(vbase + (size_t)(j0 + r) * KVD + d);
      }
      *reinterpret_cast<uint4*>(&Ks[r * LD + d]) = kv;
      *reinterpret_cast<uint4*>(&Vs[r * LD + d]) = vv;
    }
    __syncthreads();
    if (j0 > warp_last) continue;  // causal: whole tile is in this warp's future

    // S = Q K^T  (16 x 64 per warp)
    float s[SN][4];
#pragma unroll
    for (int n = 0; n < SN; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
    for (int k = 0; k < KS; ++k)
#pragma unroll
      for (int n = 0; n < SN; n += 2) {
        unsigned b[4];
        ldmatrix_x4(b, Ks + (n * 8 + (lane & 7) + (lane >> 4) * 8) * LD + k * 16 + ((lane >> 3) & 1) * 8);
        mma16816(s[n], qf[k], b[0], b[1]);
        mma16816(s[n + 1], qf[k], b[2], b[3]);
      }

    // mask + online softmax; element e: row g + (e >> 1) * 8, key j0 + n*8 + 2*qd + (e & 1)
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int n = 0; n < SN; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int key = j0 + n * 8 + 2 * qd + (e & 1), r = e >> 1;
        if (!rok[r] || key > qpos[r] || key >= kv_len) s[n][e] = -INFINITY;
        mx[r] = fmaxf(mx[r], s[n][e]);
      }
    float corr[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 1));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 2));
      const float mnew = fmaxf(m[r], mx[r]);
      corr[r] = mnew == -INFINITY ? 1.f : exp2f(m[r] - mnew);
      m[r] = mnew;
      l[r] *= corr[r];
    }
#pragma unroll
    for (int n = 0; n < SN; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int r = e >> 1;
        const float p = m[r] == -INFINITY ? 0.f : exp2f(s[n][e] - m[r]);
        s[n][e] = p;
        l[r] += p;  // lane-local partial; reduced over the quad at the end
      }
#pragma unroll
    for (int j = 0; j < ON; ++j) {
      o[j][0] *= corr[0];
      o[j][1] *= corr[0];
      o[j][2] *= corr[1];
      o[j][3] *= corr[1];
    }

    // O += P V : P's accumulator layout is the A layout of the next MMA
#pragma unroll
    for (int kk = 0; kk < kFaKeys / 16; ++kk) {
      unsigned a[4] = {as_u32(__floats2half2_rn(s[2 * kk][0], s[2 * kk][1])),
                       as_u32(__floats2half2_rn(s[2 * kk][2], s[2 * kk][3])),
                       as_u32(__floats2half2_rn(s[2 * kk + 1][0], s[2 * kk + 1][1])),
                       as_u32(__floats2half2_rn(s[2 * kk + 1][2], s[2 * kk + 1][3]))};
#pragma unroll
      for (int j = 0; j < ON; j += 2) {
        unsigned b[4];
        ldmatrix_x4_trans(b, Vs + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LD + j * 8 + (lane >> 4) * 8);
        mma16816(o[j], a, b[0], b[1]);
        mma16816(o[j + 1], a, b[2], b[3]);
      }
    }
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffff, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffff, l[r], 2);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (!rok[r]) continue;
    const float inv = 1.f / l[r];
    half* dst = out + (size_t)(tile.row0 + r0 + r * 8) * n_heads * HD + h * HD + 2 * qd;
#pragma unroll
    for (int j = 0; j < ON; ++j)
      *reinterpret_cast<half2*>(dst + j * 8) = __floats2half2_rn(o[j][2 * r] * inv, o[j][2 * r + 1] * inv);
  }
}

template <int HD>
static void attention_tc_t(const half* q, int q_stride, const half* kc, const half* vc, const AttnTile* tiles,
                           int n_tiles, half* out, int n_heads, int n_kv, int max_ctx, cudaStream_t s) {
  constexpr size_t smem = fa_smem_bytes<HD>();
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(attn_tc_kernel<HD>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    attr = true;
  }
  dim3 grid(n_tiles, n_heads);
  float scale_log2 = 1.4426950408889634f / sqrtf((float)HD);
  attn_tc_kernel<HD><<<grid, 128, smem, s>>>(q, q_stride, kc, vc, tiles, out, n_heads, n_kv, max_ctx, scale_log2);
}

void attention_tc(const half* q, int q_stride, const half* kc, const half* vc, const AttnTile* tiles, int n_tiles,
                  half* out, int n_heads, int n_kv, int hd, int max_ctx, cudaStream_t s) {
  if (n_tiles == 0) return;
  if (hd == 64) attention_tc_t<64>(q, q_stride, kc, vc, tiles, n_tiles, out, n_heads, n_kv, max_ctx, s);
  else if (hd == 128) attention_tc_t<128>(q, q_stride, kc, vc, tiles, n_tiles, out, n_heads, n_kv, max_ctx, s);
  else {
    fprintf(stderr, "attention_tc: head_dim %d not supported\n", hd);
    abort();
  }
}

// ---------------------------------------------------------------- SwiGLU

// one thread per element; a warp covers 32 consecutive columns of one row
// (H is a multiple of 32), which is exactly one int8 activation block.
__global__ void silu_mul_kernel(const half* gu, half* out, int T, int H, ActQ aq) {
  size_t total = (size_t)T * H;
  const int lane = threadIdx.x & 31;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    size_t t = i / H, c = i % H;
    float g = __half2float(gu[t * 2 * H + c]);
    float u = __half2float(gu[t * 2 * H + H + c]);
    half h = from_float<half>(g / (1.f + __expf(-g)) * u);
    out[i] = h;
    if (aq.q) quant_block(__half2float(h), aq.q + i, aq.s + i / 32, lane);
  }
}

void silu_mul(const half* gu, half* out, int T, int H, cudaStream_t s, ActQ aq) {
  size_t total = (size_t)T * H;
  int blocks = (int)std::min<size_t>((total + 255) / 256, 8192);
  silu_mul_kernel<<<blocks, 256, 0, s>>>(gu, out, T, H, aq);
}

}  // namespace kern
}  // namespace lie
