#include "sampler.h"

#include <algorithm>
#include <cmath>

namespace lie {

int argmax(const float* x, int n) {
  int b = 0;
  for (int i = 1; i < n; ++i)
    if (x[i] > x[b]) b = i;
  return b;
}

// Temperature / top-k / top-p sampling. Only tokens within 16 nats of the
// best one (relative prob > 1e-7) are sorted; the softmax denominator still
// covers the whole vocabulary, so top-p mass is exact up to that cut.
int Sampler::sample(const float* logits, int vocab) {
  if (p_.temperature <= 0.f) return argmax(logits, vocab);
  const float inv_t = 1.f / p_.temperature;
  float mx = logits[argmax(logits, vocab)];
  const float cut = mx - 16.f * p_.temperature;
  buf_.clear();
  double total = 0;
  for (int i = 0; i < vocab; ++i) {
    float z = (logits[i] - mx) * inv_t;
    total += std::exp((double)z);
    if (logits[i] >= cut) buf_.push_back({z, i});
  }
  std::sort(buf_.begin(), buf_.end(), [](auto& a, auto& b) { return a.first > b.first; });
  int n = (int)buf_.size();
  if (p_.top_k > 0) n = std::min(n, p_.top_k);
  if (p_.top_k > 0) {  // renormalise over the kept top-k set
    total = 0;
    for (int i = 0; i < n; ++i) total += std::exp((double)buf_[i].first);
  }
  double cum = 0;
  int keep = n;
  for (int i = 0; i < n; ++i) {
    cum += std::exp((double)buf_[i].first) / total;
    if (cum >= p_.top_p) {
      keep = i + 1;
      break;
    }
  }
  double s = 0;
  for (int i = 0; i < keep; ++i) s += std::exp((double)buf_[i].first);
  std::uniform_real_distribution<double> U(0.0, s);
  double r = U(rng_);
  for (int i = 0; i < keep; ++i) {
    r -= std::exp((double)buf_[i].first);
    if (r <= 0) return buf_[i].second;
  }
  return buf_[keep - 1].second;
}

}  // namespace lie
