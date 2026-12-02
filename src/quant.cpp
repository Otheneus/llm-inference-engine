#include "quant.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "safetensors.h"

namespace lie {

WeightType parse_weight_type(const std::string& s) {
  if (s == "f16" || s == "fp16") return WeightType::F16;
  if (s == "int8" || s == "q8") return WeightType::INT8;
  if (s == "q4" || s == "int4") return WeightType::Q4;
  throw std::runtime_error("unknown weight type " + s + " (f16|int8|q4)");
}

const char* weight_type_name(WeightType t) {
  switch (t) {
    case WeightType::F16: return "f16";
    case WeightType::INT8: return "int8";
    case WeightType::Q4: return "q4";
  }
  return "?";
}

QuantInt8 quantize_int8(const float* w, int N, int K) {
  QuantInt8 r;
  r.q.resize((size_t)N * K);
  r.scale.resize(N);
#pragma omp parallel for
  for (int n = 0; n < N; ++n) {
    const float* row = w + (size_t)n * K;
    float amax = 0;
    for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(row[k]));
    float s = amax > 0 ? amax / 127.f : 1.f;
    r.scale[n] = s;
    float inv = 1.f / s;
    for (int k = 0; k < K; ++k) {
      int q = (int)std::lrint(row[k] * inv);
      r.q[(size_t)n * K + k] = (int8_t)std::clamp(q, -127, 127);
    }
  }
  return r;
}

QuantQ4 quantize_q4(const float* w, int N, int K) {
  if (K % kQ4Group) throw std::runtime_error("q4: K must be a multiple of 32");
  const int G = K / kQ4Group;
  QuantQ4 r;
  r.q.resize((size_t)N * K / 2);
  r.scale.resize((size_t)N * G);
#pragma omp parallel for
  for (int n = 0; n < N; ++n) {
    for (int g = 0; g < G; ++g) {
      const float* x = w + (size_t)n * K + g * kQ4Group;
      float amax = 0, mval = 0;
      for (int i = 0; i < kQ4Group; ++i)
        if (std::fabs(x[i]) > amax) { amax = std::fabs(x[i]); mval = x[i]; }
      // round the scale through fp16 first so packing uses the stored value
      uint16_t dh = f32_to_f16(mval / -8.f);
      float d = f16_to_f32(dh);
      float id = d != 0.f ? 1.f / d : 0.f;
      r.scale[(size_t)n * G + g] = dh;
      uint8_t* dst = &r.q[((size_t)n * K + g * kQ4Group) / 2];
      for (int i = 0; i < kQ4Group / 2; ++i) {
        int a = std::clamp((int)std::lrint(x[i] * id) + 8, 0, 15);
        int b = std::clamp((int)std::lrint(x[i + 16] * id) + 8, 0, 15);
        dst[i] = (uint8_t)(a | (b << 4));
      }
    }
  }
  return r;
}

void dequantize_int8(const QuantInt8& q, int N, int K, float* out) {
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) out[(size_t)n * K + k] = q.q[(size_t)n * K + k] * q.scale[n];
}

void dequantize_q4(const QuantQ4& q, int N, int K, float* out) {
  const int G = K / kQ4Group;
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) {
      int g = k / kQ4Group, j = k % kQ4Group;
      uint8_t b = q.q[((size_t)n * K + g * kQ4Group) / 2 + (j & 15)];
      int v = j < 16 ? (b & 15) : (b >> 4);
      out[(size_t)n * K + k] = (v - 8) * f16_to_f32(q.scale[(size_t)n * G + k / kQ4Group]);
    }
}

}  // namespace lie
