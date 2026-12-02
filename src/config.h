#pragma once
#include <string>

namespace lie {

struct ModelConfig {
  int dim = 0;          // hidden_size
  int hidden = 0;       // intermediate_size
  int n_layers = 0;
  int n_heads = 0;
  int n_kv_heads = 0;
  int head_dim = 0;
  int vocab = 0;
  int max_seq = 0;
  float rope_theta = 10000.f;
  float norm_eps = 1e-5f;
  bool tie_embeddings = false;
  int bos = 1, eos = 2;

  int q_dim() const { return n_heads * head_dim; }
  int kv_dim() const { return n_kv_heads * head_dim; }

  static ModelConfig load(const std::string& model_dir);
};

}  // namespace lie
