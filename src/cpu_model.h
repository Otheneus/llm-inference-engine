// Plain C++ fp32 reference implementation of a Llama decoder.
// Slow but simple: used to check the math against PyTorch and as the
// ground truth for the CUDA path.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "config.h"

namespace lie {

// Called with intermediate activations (rows x cols, fp32) when set.
using DumpFn = std::function<void(const std::string& name, const float* data, int rows, int cols)>;

class CpuModel {
 public:
  explicit CpuModel(const std::string& model_dir);
  const ModelConfig& config() const { return cfg_; }

  // Runs tokens at positions [start_pos, start_pos + n). KV cache keeps
  // earlier positions. Returns logits for the last token, or for every
  // token if all_logits (n x vocab, row-major).
  std::vector<float> forward(const std::vector<int>& tokens, int start_pos, bool all_logits = false,
                             const DumpFn& dump = nullptr);
  void reset() {}  // cache is overwritten by position, nothing to clear

 private:
  struct Layer {
    std::vector<float> attn_norm, ffn_norm;
    std::vector<float> wq, wk, wv, wo;  // [out][in]
    std::vector<float> w_gate, w_up, w_down;
  };
  ModelConfig cfg_;
  std::vector<float> embed_, final_norm_, lm_head_;
  std::vector<Layer> layers_;
  std::vector<float> k_cache_, v_cache_;  // [layer][pos][kv_dim]
  int cache_len_ = 0;
};

// Shared helpers (also used by tests).
void cpu_rmsnorm(float* out, const float* x, const float* w, int n, float eps);
void cpu_matmul(float* out, const float* x, const float* w, int rows, int in, int out_dim);
void cpu_rope(float* v, int n_heads, int head_dim, int pos, float theta);

}  // namespace lie
