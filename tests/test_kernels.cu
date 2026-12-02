// GPU kernel tests against the CPU reference math (random data, no model).
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "cpu_model.h"
#include "cuda/kernels.cuh"
#include "quant.h"
#include "safetensors.h"

using namespace lie;
using namespace lie::kern;

static int fails = 0;

template <typename T>
static T* dev(const std::vector<T>& h) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, h.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
template <typename T>
static std::vector<T> host(const T* d, size_t n) {
  std::vector<T> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}
static std::vector<uint16_t> f16v(const std::vector<float>& v) {
  std::vector<uint16_t> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = f32_to_f16(v[i]);
  return h;
}
static std::vector<float> roundtrip(const std::vector<float>& v) {
  std::vector<float> r(v.size());
  for (size_t i = 0; i < v.size(); ++i) r[i] = f16_to_f32(f32_to_f16(v[i]));
  return r;
}

static double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
  double mx = 0, ref = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, (double)std::fabs(a[i] - b[i]));
    ref = std::max(ref, (double)std::fabs(b[i]));
  }
  return mx / (ref + 1e-12);
}

static void report(const char* name, double err, double tol) {
  bool ok = err <= tol;
  printf("%-40s rel err %.2e %s\n", name, err, ok ? "ok" : "FAIL");
  if (!ok) ++fails;
}

static void test_gemm(int T, int N, int K, int wtype, int path) {
  std::mt19937 rng(T * 7 + N + wtype);
  std::normal_distribution<float> D(0, 1);
  std::vector<float> x((size_t)T * K), w((size_t)N * K);
  for (auto& v : x) v = D(rng);
  for (auto& v : w) v = D(rng) * 0.02f;
  x = roundtrip(x);
  std::vector<float> wref(w.size());
  DevWeight W;
  W.N = N;
  W.K = K;
  W.type = wtype;
  std::vector<void*> frees;
  if (wtype == 0) {
    wref = roundtrip(w);
    auto* p = dev(f16v(w));
    W.f16 = (const half*)p;
    frees.push_back(p);
  } else if (wtype == 1) {
    auto q = quantize_int8(w.data(), N, K);
    dequantize_int8(q, N, K, wref.data());
    auto* a = dev(q.q);
    auto* b = dev(q.scale);
    W.q8 = a;
    W.s8 = b;
    frees.push_back(a);
    frees.push_back(b);
  } else {
    auto q = quantize_q4(w.data(), N, K);
    dequantize_q4(q, N, K, wref.data());
    auto* a = dev(q.q);
    auto* b = dev(q.scale);
    W.q4 = a;
    W.s4 = (const half*)b;
    frees.push_back(a);
    frees.push_back(b);
  }
  std::vector<float> ref((size_t)T * N);
  cpu_matmul(ref.data(), x.data(), wref.data(), T, K, N);

  std::vector<float> xpad = x;
  xpad.resize((size_t)std::max(T, 16) * K, 0.f);  // skinny path reads 16 rows
  auto* dx = dev(f16v(xpad));
  float* dy;
  half* scratch;
  CUDA_CHECK(cudaMalloc(&dy, ref.size() * 4));
  CUDA_CHECK(cudaMalloc(&scratch, (size_t)N * K * 2));
  set_gemm_path(path);
  gemm((const half*)dx, W, dy, T, scratch, 0);
  set_gemm_path(0);
  CUDA_CHECK(cudaDeviceSynchronize());
  auto y = host(dy, ref.size());
  char name[96];
  snprintf(name, sizeof name, "gemm %s T=%d N=%d K=%d %s", path == 1 ? "gemv" : path == 3 ? "skinny" : "tc", T, N, K,
           wtype == 0 ? "f16" : wtype == 1 ? "int8" : "q4");
  // the quantised GEMV also quantises activations to int8 (blocks of 32)
  report(name, rel_err(y, ref), (wtype != 0 && path == 1) ? 1.5e-2 : 5e-3);
  cudaFree(dx);
  cudaFree(dy);
  cudaFree(scratch);
  for (auto* p : frees) cudaFree(p);
}

// Naive attention on the host over the same fp16-rounded K/V.
static void test_attention(int n_seqs, int prompt, int decode_mode, int splits, bool tc = false) {
  const int n_heads = 32, n_kv = 4, hd = 64, max_ctx = 256, KVD = n_kv * hd;
  std::mt19937 rng(n_seqs * 100 + prompt + splits);
  std::normal_distribution<float> D(0, 1);
  // cache content for every slot
  std::vector<float> kc((size_t)n_seqs * max_ctx * KVD), vc(kc.size());
  for (auto& v : kc) v = D(rng);
  for (auto& v : vc) v = D(rng);
  kc = roundtrip(kc);
  vc = roundtrip(vc);
  // rows: decode_mode -> one query per seq at pos prompt-1 (+seq);
  // else every seq has a `prompt` long prefill chunk starting at 0
  std::vector<AttnTile> tiles;
  std::vector<int> row_slot, row_pos;
  for (int s = 0; s < n_seqs; ++s) {
    if (decode_mode) {
      row_slot.push_back(s);
      row_pos.push_back(prompt - 1 + s * 3);
    } else {
      for (int p = 0; p < prompt; ++p) {
        row_slot.push_back(s);
        row_pos.push_back(p);
      }
    }
  }
  int T = (int)row_slot.size();
  const int tile_rows = tc ? kFaTileRows : kAttnRows;
  for (int i = 0; i < T; ++i) {
    if (!tiles.empty() && tiles.back().slot == row_slot[i] && tiles.back().n < tile_rows &&
        tiles.back().pos0 + tiles.back().n == row_pos[i])
      tiles.back().n++;
    else
      tiles.push_back({i, 1, row_slot[i], row_pos[i]});
  }
  int q_stride = n_heads * hd + 2 * KVD;
  std::vector<float> q((size_t)T * q_stride);
  for (auto& v : q) v = D(rng);
  q = roundtrip(q);

  std::vector<float> ref((size_t)T * n_heads * hd, 0.f);
  float scale = 1.f / std::sqrt((float)hd);
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < n_heads; ++h) {
      int kvh = h / (n_heads / n_kv), s = row_slot[t], P = row_pos[t];
      std::vector<double> sc(P + 1);
      double mx = -1e30;
      for (int j = 0; j <= P; ++j) {
        double a = 0;
        for (int d = 0; d < hd; ++d)
          a += q[(size_t)t * q_stride + h * hd + d] * kc[((size_t)s * max_ctx + j) * KVD + kvh * hd + d];
        sc[j] = a * scale;
        mx = std::max(mx, sc[j]);
      }
      double sum = 0;
      for (auto& v : sc) sum += (v = std::exp(v - mx));
      for (int j = 0; j <= P; ++j)
        for (int d = 0; d < hd; ++d)
          ref[(size_t)t * n_heads * hd + h * hd + d] +=
              sc[j] / sum * vc[((size_t)s * max_ctx + j) * KVD + kvh * hd + d];
    }

  auto* dq = dev(f16v(q));
  auto* dk = dev(f16v(kc));
  auto* dv = dev(f16v(vc));
  auto* dt = dev(tiles);
  half* dout;
  float* ws;
  CUDA_CHECK(cudaMalloc(&dout, ref.size() * 2));
  CUDA_CHECK(cudaMalloc(&ws, attention_ws_floats(T, n_heads, hd, splits) * 4));
  int max_kv = 0;
  for (int p : row_pos) max_kv = std::max(max_kv, p + 1);
  if (tc)
    attention_tc((const half*)dq, q_stride, (const half*)dk, (const half*)dv, dt, (int)tiles.size(), dout, n_heads,
                 n_kv, hd, max_ctx, 0);
  else
    attention((const half*)dq, q_stride, (const half*)dk, (const half*)dv, dt, (int)tiles.size(), dout, T, n_heads,
              n_kv, hd, max_ctx, splits, max_kv, ws, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  auto o16 = host((const uint16_t*)dout, ref.size());
  std::vector<float> o(ref.size());
  for (size_t i = 0; i < o.size(); ++i) o[i] = f16_to_f32(o16[i]);
  char name[96];
  snprintf(name, sizeof name, "attention%s seqs=%d %s=%d splits=%d", tc ? "-tc" : "", n_seqs,
           decode_mode ? "ctx" : "prefill", prompt, splits);
  report(name, rel_err(o, ref), 5e-3);
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(dt);
  cudaFree(dout);
  cudaFree(ws);
}

// Weight bandwidth of the GEMV path (decode) for each format.
static void bench_gemv() {
  struct Shape { const char* name; int N, K; };
  Shape shapes[] = {{"qkv", 2560, 2048}, {"gate_up", 11264, 2048}, {"down", 2048, 5632}, {"lm_head", 32000, 2048}};
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  for (int wt = 0; wt < 3; ++wt)
    for (auto& sh : shapes)
      for (int T : {1, 4, 8}) {
        int N = sh.N, K = sh.K;
        std::vector<float> w((size_t)N * K, 0.01f);
        DevWeight W;
        W.N = N; W.K = K; W.type = wt;
        size_t bytes;
        std::vector<void*> fr;
        if (wt == 0) { auto* p = dev(f16v(w)); W.f16 = (const half*)p; fr.push_back(p); bytes = (size_t)N * K * 2; }
        else if (wt == 1) { auto q = quantize_int8(w.data(), N, K); auto* p = dev(q.q); auto* s = dev(q.scale);
          W.q8 = p; W.s8 = s; fr = {p, s}; bytes = q.q.size() + q.scale.size() * 4; }
        else { auto q = quantize_q4(w.data(), N, K); auto* p = dev(q.q); auto* s = dev(q.scale);
          W.q4 = p; W.s4 = (const half*)s; fr = {p, s}; bytes = q.q.size() + q.scale.size() * 2; }
        half *x, *y, *scr;
        cudaMalloc(&scr, (size_t)32 * K * 2);
        cudaMalloc(&x, (size_t)T * K * 2);
        cudaMemset(x, 0, (size_t)T * K * 2);
        cudaMalloc(&y, (size_t)T * N * 2);
        for (int i = 0; i < 50; ++i) gemm(x, W, y, T, scr, 0);
        cudaEventRecord(a);
        const int it = 50;
        for (int i = 0; i < it; ++i) gemm(x, W, y, T, scr, 0);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        ms /= it;
        printf("%-5s %-8s T=%d  %7.1f us  %6.1f GB/s\n", wt == 0 ? "f16" : wt == 1 ? "int8" : "q4", sh.name, T,
               ms * 1e3, bytes / (ms * 1e-3) / 1e9);
        cudaFree(x); cudaFree(y); cudaFree(scr);
        for (auto* p : fr) cudaFree(p);
      }
}

// Prefill GEMM throughput (TFLOPS) at M = 512 on the model's shapes.
static void bench_tc() {
  struct Shape { const char* name; int N, K; };
  Shape shapes[] = {{"qkv", 2560, 2048}, {"o", 2048, 2048}, {"gate_up", 11264, 2048}, {"down", 2048, 5632}};
  const int M = 512;
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  for (auto& sh : shapes) {
    std::vector<float> w((size_t)sh.N * sh.K, 0.01f);
    DevWeight W;
    W.N = sh.N; W.K = sh.K; W.type = 0;
    auto* pw = dev(f16v(w));
    W.f16 = (const half*)pw;
    half *x, *y;
    cudaMalloc(&x, (size_t)M * sh.K * 2);
    cudaMemset(x, 0, (size_t)M * sh.K * 2);
    cudaMalloc(&y, (size_t)M * sh.N * 2);
    for (int i = 0; i < 20; ++i) gemm(x, W, y, M, nullptr, 0);
    cudaEventRecord(a);
    for (int i = 0; i < 100; ++i) gemm(x, W, y, M, nullptr, 0);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    ms /= 100;
    printf("%-8s %dx%dx%d  %7.1f us  %5.1f TFLOPS\n", sh.name, M, sh.N, sh.K, ms * 1e3,
           2.0 * M * sh.N * sh.K / (ms * 1e-3) / 1e12);
    cudaFree(x); cudaFree(y); cudaFree(pw);
  }
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--bench-tc") {
    bench_tc();
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--bench") {
    bench_gemv();
    return 0;
  }
  for (int wt = 0; wt < 3; ++wt) {
    for (int T : {1, 3, 8, 11, 16}) test_gemm(T, 2560, 2048, wt, 1);
    test_gemm(5, 2048, 5632, wt, 1);
    for (int T : {9, 17, 64, 100, 300}) test_gemm(T, 2560, 2048, wt, 2);
    for (int T : {2, 5, 16}) test_gemm(T, 2560, 2048, wt, 3);
    test_gemm(12, 2048, 5632, wt, 3);
    test_gemm(77, 1000, 5632, wt, 2);  // N not a multiple of the tile
  }
  test_attention(1, 1, 0, 1);
  test_attention(1, 37, 0, 1);
  test_attention(3, 100, 0, 1);
  test_attention(4, 200, 1, 1);
  test_attention(4, 200, 1, 8);
  test_attention(1, 250, 1, 16);
  test_attention(1, 16, 0, 1, true);
  test_attention(1, 64, 0, 1, true);
  test_attention(2, 200, 0, 1, true);
  test_attention(1, 256, 0, 1, true);
  if (fails) {
    printf("%d kernel tests FAILED\n", fails);
    return 1;
  }
  printf("all kernel tests passed\n");
  return 0;
}
