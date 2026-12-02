#include "config.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

#include "json.h"

namespace lie {

ModelConfig ModelConfig::load(const std::string& dir) {
  std::ifstream f(dir + "/config.json");
  if (!f) throw std::runtime_error("cannot open " + dir + "/config.json");
  std::stringstream ss;
  ss << f.rdbuf();
  Json j = Json::parse(ss.str());
  std::string mt = j.get("model_type", std::string("llama"));
  if (mt != "llama" && mt != "mistral") throw std::runtime_error("unsupported model_type " + mt);
  if (j.has("rope_scaling") && !j["rope_scaling"].is_null())
    throw std::runtime_error("rope_scaling not supported yet");
  ModelConfig c;
  c.dim = (int)j["hidden_size"].i64();
  c.hidden = (int)j["intermediate_size"].i64();
  c.n_layers = (int)j["num_hidden_layers"].i64();
  c.n_heads = (int)j["num_attention_heads"].i64();
  c.n_kv_heads = (int)j.get("num_key_value_heads", (double)c.n_heads);
  c.head_dim = (int)j.get("head_dim", (double)(c.dim / c.n_heads));
  c.vocab = (int)j["vocab_size"].i64();
  c.max_seq = (int)j.get("max_position_embeddings", 2048.0);
  c.rope_theta = (float)j.get("rope_theta", 10000.0);
  c.norm_eps = (float)j.get("rms_norm_eps", 1e-5);
  c.tie_embeddings = j.get_bool("tie_word_embeddings", false);
  c.bos = (int)j.get("bos_token_id", 1.0);
  c.eos = (int)j.get("eos_token_id", 2.0);
  return c;
}

}  // namespace lie
