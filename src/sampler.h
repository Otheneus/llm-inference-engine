#pragma once
#include <cstdint>
#include <random>
#include <vector>

namespace lie {

struct SamplingParams {
  float temperature = 0.f;  // 0 = greedy
  float top_p = 1.f;
  int top_k = 0;            // 0 = off
  uint64_t seed = 0;
};

class Sampler {
 public:
  explicit Sampler(const SamplingParams& p) : p_(p), rng_(p.seed) {}
  int sample(const float* logits, int vocab);

 private:
  SamplingParams p_;
  std::mt19937_64 rng_;
  std::vector<std::pair<float, int>> buf_;
};

int argmax(const float* x, int n);

}  // namespace lie
