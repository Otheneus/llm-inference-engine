#include "cpu_model.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "safetensors.h"

namespace lie {

void cpu_rmsnorm(float* out, const float* x, const float* w, int n, float eps) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
  float inv = 1.0f / std::sqrt((float)(ss / n) + eps);
  for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

// out[r][o] = sum_i x[r][i] * w[o][i]
void cpu_matmul(float* out, const float* x, const float* w, int rows, int in, int out_dim) {
#pragma omp parallel for schedule(static)
  for (int o = 0; o < out_dim; ++o) {
    const float* wr = w + (size_t)o * in;
    for (int r = 0; r < rows; ++r) {
      const float* xr = x + (size_t)r * in;
      float acc = 0.f;
#pragma omp simd reduction(+ : acc)
      for (int i = 0; i < in; ++i) acc += xr[i] * wr[i];
      out[(size_t)r * out_dim + o] = acc;
    }
  }
}

// HF Llama "rotate_half" RoPE: dims i and i + d/2 form a pair.
void cpu_rope(float* v, int n_heads, int head_dim, int pos, float theta) {
  const int half = head_dim / 2;
  for (int i = 0; i < half; ++i) {
    float inv_freq = 1.0f / std::pow(theta, (float)(2 * i) / head_dim);
    float ang = pos * inv_freq;
    float c = std::cos(ang), s = std::sin(ang);
    for (int h = 0; h < n_heads; ++h) {
      float* p = v + h * head_dim;
      float a = p[i], b = p[i + half];
      p[i] = a * c - b * s;
      p[i + half] = b * c + a * s;
    }
  }
}

CpuModel::CpuModel(const std::string& dir) : cfg_(ModelConfig::load(dir)) {
  SafeTensors st(dir);
  embed_ = st.to_f32("model.embed_tokens.weight");
  final_norm_ = st.to_f32("model.norm.weight");
  lm_head_ = (cfg_.tie_embeddings || !st.has("lm_head.weight")) ? embed_ : st.to_f32("lm_head.weight");
  layers_.resize(cfg_.n_layers);
  for (int l = 0; l < cfg_.n_layers; ++l) {
    std::string p = "model.layers." + std::to_string(l) + ".";
    Layer& L = layers_[l];
    L.attn_norm = st.to_f32(p + "input_layernorm.weight");
    L.ffn_norm = st.to_f32(p + "post_attention_layernorm.weight");
    L.wq = st.to_f32(p + "self_attn.q_proj.weight");
    L.wk = st.to_f32(p + "self_attn.k_proj.weight");
    L.wv = st.to_f32(p + "self_attn.v_proj.weight");
    L.wo = st.to_f32(p + "self_attn.o_proj.weight");
    L.w_gate = st.to_f32(p + "mlp.gate_proj.weight");
    L.w_up = st.to_f32(p + "mlp.up_proj.weight");
    L.w_down = st.to_f32(p + "mlp.down_proj.weight");
  }
  size_t cache = (size_t)cfg_.n_layers * cfg_.max_seq * cfg_.kv_dim();
  k_cache_.assign(cache, 0.f);
  v_cache_.assign(cache, 0.f);
}

std::vector<float> CpuModel::forward(const std::vector<int>& tokens, int start_pos, bool all_logits,
                                     const DumpFn& dump) {
  const ModelConfig& c = cfg_;
  const int T = (int)tokens.size();
  const int D = c.dim, QD = c.q_dim(), KVD = c.kv_dim(), H = c.hidden, HD = c.head_dim;
  const int group = c.n_heads / c.n_kv_heads;
  if (start_pos + T > c.max_seq) throw std::runtime_error("sequence longer than max_seq");

  std::vector<float> x((size_t)T * D), xn((size_t)T * D);
  std::vector<float> q((size_t)T * QD), k((size_t)T * KVD), v((size_t)T * KVD);
  std::vector<float> att((size_t)T * QD), tmp((size_t)T * D);
  std::vector<float> g((size_t)T * H), u((size_t)T * H);

  for (int t = 0; t < T; ++t)
    std::copy_n(&embed_[(size_t)tokens[t] * D], D, &x[(size_t)t * D]);
  if (dump) dump("embed", x.data(), T, D);

  const float scale = 1.0f / std::sqrt((float)HD);
  for (int l = 0; l < c.n_layers; ++l) {
    Layer& L = layers_[l];
    const std::string pfx = "layer" + std::to_string(l) + ".";
    for (int t = 0; t < T; ++t) cpu_rmsnorm(&xn[(size_t)t * D], &x[(size_t)t * D], L.attn_norm.data(), D, c.norm_eps);
    cpu_matmul(q.data(), xn.data(), L.wq.data(), T, D, QD);
    cpu_matmul(k.data(), xn.data(), L.wk.data(), T, D, KVD);
    cpu_matmul(v.data(), xn.data(), L.wv.data(), T, D, KVD);
    for (int t = 0; t < T; ++t) {
      int pos = start_pos + t;
      cpu_rope(&q[(size_t)t * QD], c.n_heads, HD, pos, c.rope_theta);
      cpu_rope(&k[(size_t)t * KVD], c.n_kv_heads, HD, pos, c.rope_theta);
      size_t off = ((size_t)l * c.max_seq + pos) * KVD;
      std::copy_n(&k[(size_t)t * KVD], KVD, &k_cache_[off]);
      std::copy_n(&v[(size_t)t * KVD], KVD, &v_cache_[off]);
    }
    if (dump) { dump(pfx + "q_rope", q.data(), T, QD); dump(pfx + "k_rope", k.data(), T, KVD); }

    // causal attention, each query sees cache positions [0, pos]
#pragma omp parallel for collapse(2) schedule(dynamic)
    for (int t = 0; t < T; ++t) {
      for (int h = 0; h < c.n_heads; ++h) {
        int pos = start_pos + t;
        int kvh = h / group;
        const float* qh = &q[(size_t)t * QD + h * HD];
        std::vector<float> sc(pos + 1);
        float mx = -1e30f;
        for (int j = 0; j <= pos; ++j) {
          const float* kj = &k_cache_[((size_t)l * c.max_seq + j) * KVD + kvh * HD];
          float s = 0;
          for (int d = 0; d < HD; ++d) s += qh[d] * kj[d];
          sc[j] = s * scale;
          mx = std::max(mx, sc[j]);
        }
        float sum = 0;
        for (int j = 0; j <= pos; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
        float* o = &att[(size_t)t * QD + h * HD];
        std::fill(o, o + HD, 0.f);
        for (int j = 0; j <= pos; ++j) {
          const float* vj = &v_cache_[((size_t)l * c.max_seq + j) * KVD + kvh * HD];
          float p = sc[j] / sum;
          for (int d = 0; d < HD; ++d) o[d] += p * vj[d];
        }
      }
    }
    cpu_matmul(tmp.data(), att.data(), L.wo.data(), T, QD, D);
    if (dump) dump(pfx + "attn_out", tmp.data(), T, D);
    for (size_t i = 0; i < x.size(); ++i) x[i] += tmp[i];

    for (int t = 0; t < T; ++t) cpu_rmsnorm(&xn[(size_t)t * D], &x[(size_t)t * D], L.ffn_norm.data(), D, c.norm_eps);
    cpu_matmul(g.data(), xn.data(), L.w_gate.data(), T, D, H);
    cpu_matmul(u.data(), xn.data(), L.w_up.data(), T, D, H);
    for (size_t i = 0; i < g.size(); ++i) {
      float a = g[i];
      g[i] = a / (1.f + std::exp(-a)) * u[i];
    }
    cpu_matmul(tmp.data(), g.data(), L.w_down.data(), T, H, D);
    if (dump) dump(pfx + "mlp_out", tmp.data(), T, D);
    for (size_t i = 0; i < x.size(); ++i) x[i] += tmp[i];
    if (dump) dump(pfx + "out", x.data(), T, D);
  }

  int first = all_logits ? 0 : T - 1;
  int rows = T - first;
  for (int t = first; t < T; ++t)
    cpu_rmsnorm(&xn[(size_t)(t - first) * D], &x[(size_t)t * D], final_norm_.data(), D, c.norm_eps);
  if (dump) dump("final_norm", xn.data(), rows, D);
  std::vector<float> logits((size_t)rows * c.vocab);
  cpu_matmul(logits.data(), xn.data(), lm_head_.data(), rows, D, c.vocab);
  if (dump) dump("logits", logits.data(), rows, c.vocab);
  cache_len_ = start_pos + T;
  return logits;
}

}  // namespace lie
