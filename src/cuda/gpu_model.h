// CUDA Llama model: fp16 / int8 / q4 weights, slot-based KV cache,
// one forward() for any mix of prefill chunks and decode tokens.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "config.h"
#include "cpu_model.h"  // DumpFn
#include "quant.h"

struct CUstream_st;

namespace lie {

struct GpuOptions {
  WeightType wtype = WeightType::F16;
  bool quant_lm_head = true;   // int8/q4 models: lm_head in int8 (llama.cpp keeps it at q6_K)
  int max_slots = 8;           // concurrent sequences in the KV cache
  int max_ctx = 2048;          // tokens per slot
  int max_tokens = 512;        // rows per forward() (prefill chunk size)
  int max_logit_rows = 512;    // rows that can ask for logits per forward()
  bool profile = false;        // time every kernel group with CUDA events
  bool cuda_graphs = true;     // replay captured graphs for decode steps
};

class GpuModel {
 public:
  GpuModel(const std::string& model_dir, const GpuOptions& opt);
  ~GpuModel();
  const ModelConfig& config() const { return cfg_; }
  const GpuOptions& options() const { return opt_; }

  // Run T tokens. Token i goes to KV slot slots[i] at position pos[i].
  // Consecutive rows of one slot must have consecutive positions.
  // Returns host pointer to logits [R][vocab] for rows logit_rows[0..R).
  const float* forward(const int* tokens, const int* slots, const int* pos, int T, const int* logit_rows, int R,
                       const DumpFn& dump = nullptr);

  size_t weight_bytes() const { return weight_bytes_; }
  size_t kv_bytes() const { return kv_bytes_; }
  size_t workspace_bytes() const { return ws_bytes_; }

  // kernel group -> total ms, call count (when profile is on)
  const std::map<std::string, std::pair<double, long>>& profile() const { return prof_; }
  void reset_profile() { prof_.clear(); }

 private:
  struct Weight;
  struct Layer;
  void upload_weight(Weight& w, std::vector<float>&& host, int N, int K, WeightType t);
  void run(int T, int R, const DumpFn& dump);
  void build_tiles(const int* slots, const int* pos, int T);

  ModelConfig cfg_;
  GpuOptions opt_;
  CUstream_st* stream_ = nullptr;
  std::vector<void*> allocs_;
  void* alloc(size_t bytes);

  std::vector<Layer*> layers_;
  Weight* lm_head_ = nullptr;
  void* embed_ = nullptr;       // half [V][D]
  float* final_norm_ = nullptr;
  void* rope_cs_ = nullptr;     // float2 [max_ctx][hd/2]
  void* k_cache_ = nullptr;     // half [L][slots][ctx][kvd]
  void* v_cache_ = nullptr;

  // activations
  float* x_ = nullptr;          // residual stream fp32 [T][D]
  void *xn_, *qkv_, *att_, *tmp_, *gu_, *h_, *scratch_;
  void* aq_buf_ = nullptr;      // int8 activations + block scales for the GEMV
  float* logits_ = nullptr;
  float* attn_ws_ = nullptr;
  int* d_ints_ = nullptr;       // tokens | slots | pos | logit rows | tiles
  int* h_ints_ = nullptr;       // pinned staging
  float* h_logits_ = nullptr;   // pinned
  int n_tiles_ = 0, n_tc_tiles_ = 0, max_kv_len_ = 0, attn_splits_ = 1;
  int max_splits_ = 16;

  size_t weight_bytes_ = 0, kv_bytes_ = 0, ws_bytes_ = 0;

  // profiling
  std::map<std::string, std::pair<double, long>> prof_;
  struct Ev;
  std::vector<Ev*> events_;

  // CUDA graphs keyed by (T, R, tiles signature) for pure decode steps
  std::map<long long, void*> graphs_;
};

}  // namespace lie
