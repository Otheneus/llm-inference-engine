// Llama / SentencePiece-style BPE tokenizer read from HF tokenizer.json.
// Handles: special (added) tokens, "Prepend ▁ + replace space" normaliser,
// rank-ordered BPE merges, byte fallback (<0xNN>) and the matching decoder.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace lie {

class Tokenizer {
 public:
  explicit Tokenizer(const std::string& tokenizer_json_path);

  // add_bos: put <s> in front like the HF post-processor does.
  std::vector<int> encode(const std::string& text, bool add_bos = true) const;
  // Decode a whole sequence (strips the single leading space like HF).
  std::string decode(const std::vector<int>& ids, bool skip_special = true) const;
  // Raw bytes of one token (▁ -> space, <0xNN> -> byte). For streaming.
  std::string token_bytes(int id) const;

  int vocab_size() const { return (int)vocab_.size(); }
  int bos_id() const { return bos_; }
  int eos_id() const { return eos_; }
  const std::string& piece(int id) const { return vocab_[id]; }

  // TinyLlama/Zephyr chat template, one user turn.
  std::string chat_prompt(const std::string& user, const std::string& system = "") const;
  // whole conversation: (role, content) pairs, role = system | user | assistant
  std::string chat_prompt(const std::vector<std::pair<std::string, std::string>>& messages) const;

 private:
  void bpe_segment(const std::string& seg, std::vector<int>& out) const;

  std::vector<std::string> vocab_;
  std::unordered_map<std::string, int> tok2id_;
  // (left id, right id) -> (rank, merged id)
  struct Merge { int rank; int id; };
  std::unordered_map<uint64_t, Merge> merges_;
  std::vector<std::pair<std::string, int>> specials_;  // added tokens
  std::vector<bool> is_special_;
  int byte_ids_[256];
  bool prepend_space_ = true;
  int bos_ = 1, eos_ = 2, unk_ = 0;
};

}  // namespace lie
