#include "gpu_model.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "cuda/kernels.cuh"
#include "safetensors.h"

namespace lie {

using kern::AttnTile;
using kern::DevWeight;

struct GpuModel::Weight {
  DevWeight d;
  size_t bytes = 0;
};

struct GpuModel::Layer {
  float* attn_norm = nullptr;
  float* ffn_norm = nullptr;
  Weight wqkv, wo, wgu, wdown;
};

struct GpuModel::Ev {
  std::string name;
  cudaEvent_t a, b;
};

#define S_ ((cudaStream_t)stream_)

void* GpuModel::alloc(size_t bytes) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, bytes));
  allocs_.push_back(p);
  return p;
}

static std::vector<uint16_t> to_f16(const std::vector<float>& v) {
  std::vector<uint16_t> h(v.size());
#pragma omp parallel for
  for (size_t i = 0; i < v.size(); ++i) h[i] = f32_to_f16(v[i]);
  return h;
}

void GpuModel::upload_weight(Weight& w, std::vector<float>&& host, int N, int K, WeightType t) {
  w.d.N = N;
  w.d.K = K;
  if (t == WeightType::F16) {
    auto h = to_f16(host);
    w.bytes = h.size() * 2;
    void* p = alloc(w.bytes);
    CUDA_CHECK(cudaMemcpy(p, h.data(), w.bytes, cudaMemcpyHostToDevice));
    w.d.type = 0;
    w.d.f16 = (const half*)p;
  } else if (t == WeightType::INT8) {
    auto q = quantize_int8(host.data(), N, K);
    void* pq = alloc(q.q.size());
    void* ps = alloc(q.scale.size() * 4);
    CUDA_CHECK(cudaMemcpy(pq, q.q.data(), q.q.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ps, q.scale.data(), q.scale.size() * 4, cudaMemcpyHostToDevice));
    w.bytes = q.q.size() + q.scale.size() * 4;
    w.d.type = 1;
    w.d.q8 = (const int8_t*)pq;
    w.d.s8 = (const float*)ps;
  } else {
    auto q = quantize_q4(host.data(), N, K);
    void* pq = alloc(q.q.size());
    void* ps = alloc(q.scale.size() * 2);
    CUDA_CHECK(cudaMemcpy(pq, q.q.data(), q.q.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ps, q.scale.data(), q.scale.size() * 2, cudaMemcpyHostToDevice));
    w.bytes = q.q.size() + q.scale.size() * 2;
    w.d.type = 2;
    w.d.q4 = (const uint8_t*)pq;
    w.d.s4 = (const half*)ps;
  }
  weight_bytes_ += w.bytes;
  host.clear();
  host.shrink_to_fit();
}

static std::vector<float> concat(std::vector<std::vector<float>> parts) {
  size_t n = 0;
  for (auto& p : parts) n += p.size();
  std::vector<float> out;
  out.reserve(n);
  for (auto& p : parts) out.insert(out.end(), p.begin(), p.end());
  return out;
}

GpuModel::GpuModel(const std::string& dir, const GpuOptions& opt) : cfg_(ModelConfig::load(dir)), opt_(opt) {
  if (opt_.max_ctx > cfg_.max_seq) opt_.max_ctx = cfg_.max_seq;
  opt_.max_tokens = std::max(opt_.max_tokens, kern::kSkinnyMaxRows);  // skinny GEMM reads 16 rows
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  stream_ = s;
  const ModelConfig& c = cfg_;
  const int D = c.dim, QD = c.q_dim(), KVD = c.kv_dim(), H = c.hidden;

  SafeTensors st(dir);
  {
    auto e = to_f16(st.to_f32("model.embed_tokens.weight"));
    embed_ = alloc(e.size() * 2);
    CUDA_CHECK(cudaMemcpy(embed_, e.data(), e.size() * 2, cudaMemcpyHostToDevice));
    weight_bytes_ += e.size() * 2;
  }
  auto upload_f32 = [&](const std::string& name) {
    auto v = st.to_f32(name);
    float* p = (float*)alloc(v.size() * 4);
    CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    weight_bytes_ += v.size() * 4;
    return p;
  };
  final_norm_ = upload_f32("model.norm.weight");
  size_t max_quant = 0;
  for (int l = 0; l < c.n_layers; ++l) {
    std::string p = "model.layers." + std::to_string(l) + ".";
    Layer* L = new Layer();
    L->attn_norm = upload_f32(p + "input_layernorm.weight");
    L->ffn_norm = upload_f32(p + "post_attention_layernorm.weight");
    upload_weight(L->wqkv,
                  concat({st.to_f32(p + "self_attn.q_proj.weight"), st.to_f32(p + "self_attn.k_proj.weight"),
                          st.to_f32(p + "self_attn.v_proj.weight")}),
                  QD + 2 * KVD, D, opt_.wtype);
    upload_weight(L->wo, st.to_f32(p + "self_attn.o_proj.weight"), D, QD, opt_.wtype);
    upload_weight(L->wgu, concat({st.to_f32(p + "mlp.gate_proj.weight"), st.to_f32(p + "mlp.up_proj.weight")}),
                  2 * H, D, opt_.wtype);
    upload_weight(L->wdown, st.to_f32(p + "mlp.down_proj.weight"), D, H, opt_.wtype);
    max_quant = std::max({max_quant, (size_t)(QD + 2 * KVD) * D, (size_t)D * QD, (size_t)2 * H * D, (size_t)D * H});
    layers_.push_back(L);
  }
  lm_head_ = new Weight();
  WeightType lt = (opt_.quant_lm_head && opt_.wtype != WeightType::F16) ? WeightType::INT8 : WeightType::F16;
  std::string lm = (c.tie_embeddings || !st.has("lm_head.weight")) ? "model.embed_tokens.weight" : "lm_head.weight";
  upload_weight(*lm_head_, st.to_f32(lm), c.vocab, D, lt);
  if (lt != WeightType::F16) max_quant = std::max(max_quant, (size_t)c.vocab * D);

  // RoPE table, computed like HF: inv_freq in fp32, angle = pos * inv_freq
  {
    int hh = c.head_dim / 2;
    std::vector<float> cs((size_t)opt_.max_ctx * hh * 2);
    for (int p = 0; p < opt_.max_ctx; ++p)
      for (int i = 0; i < hh; ++i) {
        float inv = 1.0f / std::pow(c.rope_theta, (float)(2 * i) / c.head_dim);
        float ang = (float)p * inv;
        cs[((size_t)p * hh + i) * 2] = (float)std::cos((double)ang);
        cs[((size_t)p * hh + i) * 2 + 1] = (float)std::sin((double)ang);
      }
    rope_cs_ = alloc(cs.size() * 4);
    CUDA_CHECK(cudaMemcpy(rope_cs_, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice));
  }

  kv_bytes_ = (size_t)c.n_layers * opt_.max_slots * opt_.max_ctx * KVD * 2;
  k_cache_ = alloc(kv_bytes_);
  v_cache_ = alloc(kv_bytes_);
  CUDA_CHECK(cudaMemset(k_cache_, 0, kv_bytes_));
  CUDA_CHECK(cudaMemset(v_cache_, 0, kv_bytes_));
  kv_bytes_ *= 2;

  const size_t Tm = opt_.max_tokens, Rm = opt_.max_logit_rows;
  auto ws = [&](size_t bytes) {
    ws_bytes_ += bytes;
    return alloc(bytes);
  };
  x_ = (float*)ws(Tm * D * 4);
  xn_ = ws(Tm * D * 2);
  qkv_ = ws(Tm * (QD + 2 * KVD) * 2);
  att_ = ws(Tm * QD * 2);
  tmp_ = ws(Tm * D * 2);
  gu_ = ws(Tm * 2 * H * 2);
  h_ = ws(Tm * H * 2);
  // quantised GEMV fallback quantises its input here (int8 + block scales)
  (void)max_quant;
  scratch_ = opt_.wtype != WeightType::F16 ? ws((size_t)kern::kGemvMaxRows * std::max({D, H, QD}) * 2) : nullptr;
  logits_ = (float*)ws(Rm * c.vocab * 4);
  if (opt_.wtype != WeightType::F16) {
    size_t kmax = std::max(D, H);
    aq_buf_ = ws(kern::kGemvMaxRows * kmax + kern::kGemvMaxRows * (kmax / 32) * 8);
  }
  attn_ws_ = (float*)ws(kern::attention_ws_floats(opt_.max_slots, c.n_heads, c.head_dim, max_splits_) * 4);
  size_t n_ints = 3 * Tm + Rm + 8 * Tm;  // tokens, slots, pos, rows, scalar tiles, tc tiles
  d_ints_ = (int*)ws(n_ints * 4);
  CUDA_CHECK(cudaMallocHost(&h_ints_, n_ints * 4));
  CUDA_CHECK(cudaMallocHost(&h_logits_, Rm * c.vocab * 4));
}

GpuModel::~GpuModel() {
  for (auto& g : graphs_) cudaGraphExecDestroy((cudaGraphExec_t)g.second);
  for (auto* e : events_) {
    cudaEventDestroy(e->a);
    cudaEventDestroy(e->b);
    delete e;
  }
  for (auto* p : allocs_) cudaFree(p);
  cudaFreeHost(h_ints_);
  cudaFreeHost(h_logits_);
  for (auto* l : layers_) delete l;
  delete lm_head_;
  cudaStreamDestroy(S_);
}

// Split rows into runs (same slot, consecutive positions). Runs of 16+ rows
// go to the tensor-core kernel in tiles of 64; short runs (decode) go to the
// scalar kernel in tiles of up to 8.
void GpuModel::build_tiles(const int* slots, const int* pos, int T) {
  const size_t Tm = opt_.max_tokens, Rm = opt_.max_logit_rows;
  AttnTile* tiles = (AttnTile*)(h_ints_ + 3 * Tm + Rm);
  AttnTile* tc = (AttnTile*)(h_ints_ + 3 * Tm + Rm + 4 * Tm);
  n_tiles_ = n_tc_tiles_ = 0;
  max_kv_len_ = 0;
  const bool use_tc = cfg_.head_dim == 64 || cfg_.head_dim == 128;
  for (int i = 0; i < T;) {
    int j = i + 1;
    while (j < T && slots[j] == slots[i] && pos[j] == pos[j - 1] + 1) ++j;
    int n = j - i;
    if (use_tc && n >= 16) {
      for (int r = 0; r < n; r += kern::kFaTileRows)
        tc[n_tc_tiles_++] = {i + r, std::min(kern::kFaTileRows, n - r), slots[i], pos[i] + r};
    } else {
      for (int r = 0; r < n; r += kern::kAttnRows)
        tiles[n_tiles_++] = {i + r, std::min(kern::kAttnRows, n - r), slots[i], pos[i] + r};
    }
    max_kv_len_ = std::max(max_kv_len_, pos[j - 1] + 1);
    i = j;
  }
}

const float* GpuModel::forward(const int* tokens, const int* slots, const int* pos, int T, const int* logit_rows,
                               int R, const DumpFn& dump) {
  const ModelConfig& c = cfg_;
  if (T > opt_.max_tokens || R > opt_.max_logit_rows) throw std::runtime_error("forward: batch too large");
  for (int i = 0; i < T; ++i) {
    if (slots[i] < 0 || slots[i] >= opt_.max_slots || pos[i] < 0 || pos[i] >= opt_.max_ctx)
      throw std::runtime_error("forward: slot/pos out of range");
  }
  const size_t Tm = opt_.max_tokens, Rm = opt_.max_logit_rows;
  memcpy(h_ints_, tokens, T * 4);
  memcpy(h_ints_ + Tm, slots, T * 4);
  memcpy(h_ints_ + 2 * Tm, pos, T * 4);
  memcpy(h_ints_ + 3 * Tm, logit_rows, R * 4);
  build_tiles(slots, pos, T);
  size_t n_ints = 3 * Tm + Rm + 8 * Tm;
  CUDA_CHECK(cudaMemcpyAsync(d_ints_, h_ints_, n_ints * 4, cudaMemcpyHostToDevice, S_));

  // pure decode step: one row per sequence, logits for every row
  bool decode = n_tiles_ == T && n_tc_tiles_ == 0 && R == T && T <= opt_.max_slots;
  for (int i = 0; decode && i < R; ++i) decode = logit_rows[i] == i;
  if (decode) {
    // flash-decoding: enough blocks to fill the GPU even for one sequence
    int want = (4 * 32 + T * c.n_kv_heads - 1) / (T * c.n_kv_heads);
    attn_splits_ = std::max(1, std::min(max_splits_, want));
  } else {
    attn_splits_ = 1;
  }

  if (decode && opt_.cuda_graphs && !opt_.profile && !dump) {
    long long key = T;
    auto it = graphs_.find(key);
    if (it == graphs_.end()) {
      cudaGraph_t g;
      CUDA_CHECK(cudaStreamBeginCapture(S_, cudaStreamCaptureModeThreadLocal));
      run(T, R, nullptr);
      CUDA_CHECK(cudaStreamEndCapture(S_, &g));
      cudaGraphExec_t ex;
      CUDA_CHECK(cudaGraphInstantiate(&ex, g, 0));
      cudaGraphDestroy(g);
      it = graphs_.emplace(key, (void*)ex).first;
    }
    CUDA_CHECK(cudaGraphLaunch((cudaGraphExec_t)it->second, S_));
  } else {
    run(T, R, dump);
  }
  CUDA_CHECK(cudaMemcpyAsync(h_logits_, logits_, (size_t)R * c.vocab * 4, cudaMemcpyDeviceToHost, S_));
  CUDA_CHECK(cudaStreamSynchronize(S_));
  CUDA_CHECK(cudaGetLastError());

  if (opt_.profile) {
    for (auto* e : events_) {
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e->a, e->b));
      auto& p = prof_[e->name];
      p.first += ms;
      p.second++;
    }
  }
  return h_logits_;
}

void GpuModel::run(int T, int R, const DumpFn& dump) {
  const ModelConfig& c = cfg_;
  const int D = c.dim, QD = c.q_dim(), KVD = c.kv_dim(), H = c.hidden;
  const size_t Tm = opt_.max_tokens, Rm = opt_.max_logit_rows;
  const int* d_tok = d_ints_;
  const int* d_slot = d_ints_ + Tm;
  const int* d_pos = d_ints_ + 2 * Tm;
  const int* d_rows = d_ints_ + 3 * Tm;
  const AttnTile* d_tiles = (const AttnTile*)(d_ints_ + 3 * Tm + Rm);
  const AttnTile* d_tc_tiles = (const AttnTile*)(d_ints_ + 3 * Tm + Rm + 4 * Tm);
  half* xn = (half*)xn_;
  half* qkv = (half*)qkv_;
  half* att = (half*)att_;
  half* tmp = (half*)tmp_;
  half* gu = (half*)gu_;
  half* hh = (half*)h_;
  half* scratch = (half*)scratch_;
  const size_t layer_kv = (size_t)opt_.max_slots * opt_.max_ctx * KVD;
  // decode-sized batches on quantised weights: norms / SwiGLU also emit int8
  // activations so the GEMVs skip a separate quantise kernel
  kern::ActQ aq_d, aq_h;
  const int gemv_rows = kern::gemv_auto_rows(layers_[0]->wqkv.d.type);
  if (aq_buf_ && T <= gemv_rows && R <= gemv_rows) {
    int8_t* b = (int8_t*)aq_buf_;
    aq_d.q = aq_h.q = b;
    aq_d.s = aq_h.s = (float2*)(b + (size_t)kern::kGemvMaxRows * std::max(D, H));
  }

  size_t ev_i = 0;
  auto begin = [&](const char* name) -> Ev* {
    if (!opt_.profile) return nullptr;
    if (ev_i == events_.size()) {
      Ev* e = new Ev();
      CUDA_CHECK(cudaEventCreate(&e->a));
      CUDA_CHECK(cudaEventCreate(&e->b));
      events_.push_back(e);
    }
    Ev* e = events_[ev_i++];
    e->name = name;
    CUDA_CHECK(cudaEventRecord(e->a, S_));
    return e;
  };
  auto end = [&](Ev* e) {
    if (e) CUDA_CHECK(cudaEventRecord(e->b, S_));
  };
  auto dump_f32 = [&](const std::string& n, const float* p, int rows, int cols) {
    if (!dump) return;
    std::vector<float> h((size_t)rows * cols);
    CUDA_CHECK(cudaStreamSynchronize(S_));
    CUDA_CHECK(cudaMemcpy(h.data(), p, h.size() * 4, cudaMemcpyDeviceToHost));
    dump(n, h.data(), rows, cols);
  };
  auto dump_f16 = [&](const std::string& n, const half* p, int rows, int cols, int stride) {
    if (!dump) return;
    std::vector<uint16_t> h((size_t)rows * stride);
    CUDA_CHECK(cudaStreamSynchronize(S_));
    CUDA_CHECK(cudaMemcpy(h.data(), p, h.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> f((size_t)rows * cols);
    for (int r = 0; r < rows; ++r)
      for (int i = 0; i < cols; ++i) f[(size_t)r * cols + i] = f16_to_f32(h[(size_t)r * stride + i]);
    dump(n, f.data(), rows, cols);
  };

  Ev* e = begin("embed");
  kern::embed(d_tok, (const half*)embed_, x_, T, D, S_);
  end(e);
  dump_f32("embed", x_, T, D);

  for (int l = 0; l < c.n_layers; ++l) {
    Layer& L = *layers_[l];
    const std::string pfx = "layer" + std::to_string(l) + ".";
    e = begin("rmsnorm");
    kern::add_rmsnorm(x_, l == 0 ? nullptr : tmp, L.attn_norm, xn, T, D, c.norm_eps, nullptr, S_, aq_d);
    end(e);
    if (l > 0) dump_f32("layer" + std::to_string(l - 1) + ".out", x_, T, D);

    e = begin("gemm_qkv");
    kern::gemm(xn, L.wqkv.d, qkv, T, scratch, S_, aq_d);
    end(e);
    half* kc = (half*)k_cache_ + l * layer_kv;
    half* vc = (half*)v_cache_ + l * layer_kv;
    e = begin("rope_kv");
    kern::rope_store_kv(qkv, (const float2*)rope_cs_, d_slot, d_pos, kc, vc, T, c.n_heads, c.n_kv_heads, c.head_dim,
                        opt_.max_ctx, S_);
    end(e);
    dump_f16(pfx + "q_rope", qkv, T, QD, QD + 2 * KVD);
    e = begin("attention");
    if (n_tiles_)
      kern::attention(qkv, QD + 2 * KVD, kc, vc, d_tiles, n_tiles_, att, T, c.n_heads, c.n_kv_heads, c.head_dim,
                      opt_.max_ctx, attn_splits_, max_kv_len_, attn_ws_, S_);
    if (n_tc_tiles_)
      kern::attention_tc(qkv, QD + 2 * KVD, kc, vc, d_tc_tiles, n_tc_tiles_, att, c.n_heads, c.n_kv_heads,
                         c.head_dim, opt_.max_ctx, S_);
    end(e);
    e = begin("gemm_o");
    kern::gemm(att, L.wo.d, tmp, T, scratch, S_);
    end(e);
    dump_f16(pfx + "attn_out", tmp, T, D, D);
    e = begin("rmsnorm");
    kern::add_rmsnorm(x_, tmp, L.ffn_norm, xn, T, D, c.norm_eps, nullptr, S_, aq_d);
    end(e);
    e = begin("gemm_gate_up");
    kern::gemm(xn, L.wgu.d, gu, T, scratch, S_, aq_d);
    end(e);
    e = begin("silu_mul");
    kern::silu_mul(gu, hh, T, H, S_, aq_h);
    end(e);
    e = begin("gemm_down");
    kern::gemm(hh, L.wdown.d, tmp, T, scratch, S_, aq_h);
    end(e);
    dump_f16(pfx + "mlp_out", tmp, T, D, D);
  }
  e = begin("rmsnorm");
  kern::add_rmsnorm(x_, tmp, final_norm_, xn, R, D, c.norm_eps, d_rows, S_, aq_d);
  end(e);
  dump_f32("layer" + std::to_string(c.n_layers - 1) + ".out", x_, T, D);
  dump_f16("final_norm", xn, R, D, D);
  e = begin("lm_head");
  kern::gemm(xn, lm_head_->d, logits_, R, scratch, S_, aq_d);
  end(e);
  dump_f32("logits", logits_, R, c.vocab);
}

}  // namespace lie
