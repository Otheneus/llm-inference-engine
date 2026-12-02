// Weight-only quantisation formats (host side pack/unpack).
//  INT8: per output row, symmetric. w ~= q * scale[row], q in [-127, 127].
//  Q4  : groups of 32 along K, Q4_0-style. w ~= (q - 8) * d, q in [0, 15],
//        d = (signed value with largest |w|) / -8, stored as fp16.
//        Inside a group, byte j holds k = j in the low nibble and k = j + 16
//        in the high nibble (llama.cpp Q4_0 order), so four bytes of low or
//        high nibbles line up with four consecutive int8 activations (dp4a).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace lie {

enum class WeightType { F16, INT8, Q4 };
constexpr int kQ4Group = 32;

WeightType parse_weight_type(const std::string& s);
const char* weight_type_name(WeightType t);

struct QuantInt8 {
  std::vector<int8_t> q;     // [N][K]
  std::vector<float> scale;  // [N]
};
struct QuantQ4 {
  std::vector<uint8_t> q;        // [N][K/2]
  std::vector<uint16_t> scale;   // [N][K/32] fp16 bits
};

QuantInt8 quantize_int8(const float* w, int N, int K);
QuantQ4 quantize_q4(const float* w, int N, int K);
void dequantize_int8(const QuantInt8& q, int N, int K, float* out);
void dequantize_q4(const QuantQ4& q, int N, int K, float* out);

}  // namespace lie
