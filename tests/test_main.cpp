// Unit tests that need no model files (run in CI).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "cpu_model.h"
#include "json.h"
#include "quant.h"
#include "safetensors.h"

using namespace lie;

static int fails = 0;
#define CHECK(c)                                                  \
  do {                                                            \
    if (!(c)) {                                                   \
      fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); \
      ++fails;                                                    \
    }                                                             \
  } while (0)

static void test_json() {
  Json j = Json::parse(R"({"a": [1, 2.5, -3e2], "b": "xé\n", "c": {"d": true, "e": null}})");
  CHECK(j["a"].size() == 3);
  CHECK(j["a"][2].num() == -300);
  CHECK(j["b"].str() == "x\xC3\xA9\n");
  CHECK(j["c"]["d"].boolean());
  CHECK(j["c"]["e"].is_null());
  CHECK(json_quote("a\"b\n") == "\"a\\\"b\\n\"");
}

static void test_half() {
  std::mt19937 rng(1);
  std::normal_distribution<float> N(0, 3);
  for (int i = 0; i < 10000; ++i) {
    float x = N(rng);
    float y = f16_to_f32(f32_to_f16(x));
    CHECK(std::fabs(x - y) <= std::fabs(x) * 1e-3f + 1e-7f);
  }
  CHECK(f16_to_f32(f32_to_f16(65504.f)) == 65504.f);
  CHECK(std::isinf(f16_to_f32(f32_to_f16(1e6f))));
  CHECK(f16_to_f32(0x0001) > 0);  // subnormal
  CHECK(bf16_to_f32(0x3F80) == 1.0f);
}

static void test_quant() {
  const int N = 16, K = 256;
  std::mt19937 rng(2);
  std::normal_distribution<float> D(0, 0.02f);
  std::vector<float> w(N * K), r(N * K);
  for (auto& x : w) x = D(rng);
  auto q8 = quantize_int8(w.data(), N, K);
  dequantize_int8(q8, N, K, r.data());
  double e8 = 0, s = 0;
  for (int i = 0; i < N * K; ++i) { e8 += (w[i] - r[i]) * (w[i] - r[i]); s += w[i] * w[i]; }
  CHECK(e8 / s < 1e-4);
  auto q4 = quantize_q4(w.data(), N, K);
  dequantize_q4(q4, N, K, r.data());
  double e4 = 0;
  for (int i = 0; i < N * K; ++i) e4 += (w[i] - r[i]) * (w[i] - r[i]);
  CHECK(e4 / s < 2e-2);
  CHECK(e4 > e8);
}

static void test_rope_rms() {
  // RoPE keeps the norm of each (i, i+d/2) pair; pos 0 is identity.
  std::vector<float> v(64), v0;
  for (int i = 0; i < 64; ++i) v[i] = (float)i / 10;
  v0 = v;
  cpu_rope(v.data(), 1, 64, 0, 10000.f);
  for (int i = 0; i < 64; ++i) CHECK(std::fabs(v[i] - v0[i]) < 1e-6f);
  cpu_rope(v.data(), 1, 64, 17, 10000.f);
  for (int i = 0; i < 32; ++i) {
    float a = v0[i] * v0[i] + v0[i + 32] * v0[i + 32];
    float b = v[i] * v[i] + v[i + 32] * v[i + 32];
    CHECK(std::fabs(a - b) < 1e-3f * (a + 1));
  }
  std::vector<float> x = {1, 2, 3, 4}, w = {1, 1, 1, 1}, o(4);
  cpu_rmsnorm(o.data(), x.data(), w.data(), 4, 0.f);
  float rms = std::sqrt((1 + 4 + 9 + 16) / 4.f);
  CHECK(std::fabs(o[3] - 4 / rms) < 1e-5f);
}

int main() {
  test_json();
  test_half();
  test_quant();
  test_rope_rms();
  if (fails) {
    fprintf(stderr, "%d failures\n", fails);
    return 1;
  }
  printf("all unit tests passed\n");
  return 0;
}
