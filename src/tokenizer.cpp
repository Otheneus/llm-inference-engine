#include "tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <queue>
#include <sstream>
#include <stdexcept>

#include "json.h"

namespace lie {

static const std::string kSpace = "\xE2\x96\x81";  // U+2581 '▁'

static std::string read_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static uint64_t pair_key(int a, int b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; }

static size_t utf8_len(unsigned char c) {
  if (c < 0x80) return 1;
  if ((c >> 5) == 0x6) return 2;
  if ((c >> 4) == 0xE) return 3;
  if ((c >> 3) == 0x1E) return 4;
  return 1;  // invalid lead byte: treat as one byte
}

Tokenizer::Tokenizer(const std::string& path) {
  Json j = Json::parse(read_file(path));
  const Json& model = j["model"];
  if (model["type"].str() != "BPE") throw std::runtime_error("tokenizer: only BPE supported");
  const Json& vocab = model["vocab"];
  vocab_.resize(vocab.size());
  for (auto& kv : vocab.obj()) {
    int id = (int)kv.second.i64();
    if (id >= (int)vocab_.size()) vocab_.resize(id + 1);
    vocab_[id] = kv.first;
    tok2id_[kv.first] = id;
  }
  for (int b = 0; b < 256; ++b) {
    char buf[8];
    snprintf(buf, sizeof buf, "<0x%02X>", b);
    auto it = tok2id_.find(buf);
    byte_ids_[b] = it == tok2id_.end() ? -1 : it->second;
  }
  const auto& merges = model["merges"].arr();
  for (size_t r = 0; r < merges.size(); ++r) {
    std::string a, b;
    if (merges[r].is_string()) {
      const std::string& m = merges[r].str();
      size_t sp = m.find(' ');
      a = m.substr(0, sp);
      b = m.substr(sp + 1);
    } else {
      a = merges[r][0].str();
      b = merges[r][1].str();
    }
    auto ia = tok2id_.find(a), ib = tok2id_.find(b), im = tok2id_.find(a + b);
    if (ia == tok2id_.end() || ib == tok2id_.end() || im == tok2id_.end()) continue;
    uint64_t k = pair_key(ia->second, ib->second);
    if (!merges_.count(k)) merges_[k] = {(int)r, im->second};
  }
  is_special_.assign(vocab_.size(), false);
  if (j.has("added_tokens")) {
    for (auto& t : j["added_tokens"].arr()) {
      int id = (int)t["id"].i64();
      specials_.push_back({t["content"].str(), id});
      if (id < (int)is_special_.size()) is_special_[id] = true;
    }
  }
  // longest match first when splitting on specials
  std::sort(specials_.begin(), specials_.end(),
            [](auto& x, auto& y) { return x.first.size() > y.first.size(); });
  auto find_id = [&](const char* s, int d) {
    auto it = tok2id_.find(s);
    return it == tok2id_.end() ? d : it->second;
  };
  bos_ = find_id("<s>", 1);
  eos_ = find_id("</s>", 2);
  unk_ = find_id("<unk>", 0);
}

// BPE over one normalised segment. Symbols live in a linked list and a
// min-heap keyed by (rank, position) picks the next merge, so long inputs
// (whole documents have no pre-tokenizer here) stay O(n log n).
void Tokenizer::bpe_segment(const std::string& s, std::vector<int>& out) const {
  struct Sym { int id; int prev; int next; bool alive; };
  std::vector<Sym> sy;
  sy.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    size_t n = std::min(utf8_len((unsigned char)s[i]), s.size() - i);
    std::string ch = s.substr(i, n);
    auto it = tok2id_.find(ch);
    if (it != tok2id_.end()) {
      sy.push_back({it->second, 0, 0, true});
    } else {
      for (size_t k = 0; k < n; ++k) {
        int b = byte_ids_[(unsigned char)ch[k]];
        sy.push_back({b >= 0 ? b : unk_, 0, 0, true});
      }
    }
    i += n;
  }
  const int n = (int)sy.size();
  for (int i = 0; i < n; ++i) { sy[i].prev = i - 1; sy[i].next = i + 1 < n ? i + 1 : -1; }

  struct Cand { int rank; int left; int right_id; int left_id; };
  auto cmp = [](const Cand& a, const Cand& b) {
    return a.rank != b.rank ? a.rank > b.rank : a.left > b.left;
  };
  std::priority_queue<Cand, std::vector<Cand>, decltype(cmp)> pq(cmp);
  auto push = [&](int l) {
    if (l < 0) return;
    int r = sy[l].next;
    if (r < 0) return;
    auto it = merges_.find(pair_key(sy[l].id, sy[r].id));
    if (it != merges_.end()) pq.push({it->second.rank, l, sy[r].id, sy[l].id});
  };
  for (int i = 0; i + 1 < n; ++i) push(i);
  while (!pq.empty()) {
    Cand c = pq.top();
    pq.pop();
    Sym& L = sy[c.left];
    if (!L.alive || L.id != c.left_id || L.next < 0) continue;
    Sym& R = sy[L.next];
    if (R.id != c.right_id) continue;  // stale entry
    auto it = merges_.find(pair_key(L.id, R.id));
    if (it == merges_.end() || it->second.rank != c.rank) continue;
    L.id = it->second.id;
    R.alive = false;
    L.next = R.next;
    if (R.next >= 0) sy[R.next].prev = c.left;
    push(L.prev);
    push(c.left);
  }
  for (int i = 0; i >= 0 && i < n; i = sy[i].next) out.push_back(sy[i].id);
}

std::vector<int> Tokenizer::encode(const std::string& text, bool add_bos) const {
  std::vector<int> out;
  if (add_bos) out.push_back(bos_);
  // split on special tokens; each plain chunk is normalised on its own
  size_t pos = 0, start = 0;
  auto flush = [&](size_t end) {
    if (end <= start) return;
    std::string seg = text.substr(start, end - start);
    // Metaspace "first" scheme (what HF/sentencepiece do for Llama): only the
    // chunk at offset 0 gets a ▁ prepended, and only if it has no leading space.
    std::string norm = (prepend_space_ && start == 0 && seg[0] != ' ') ? kSpace : "";
    for (char c : seg) {
      if (c == ' ') norm += kSpace;
      else norm += c;
    }
    bpe_segment(norm, out);
  };
  while (pos < text.size()) {
    bool hit = false;
    for (auto& sp : specials_) {
      if (text.compare(pos, sp.first.size(), sp.first) == 0) {
        flush(pos);
        out.push_back(sp.second);
        pos += sp.first.size();
        start = pos;
        hit = true;
        break;
      }
    }
    if (!hit) ++pos;
  }
  flush(text.size());
  return out;
}

std::string Tokenizer::token_bytes(int id) const {
  if (id < 0 || id >= (int)vocab_.size()) return "";
  const std::string& p = vocab_[id];
  if (p.size() == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
    return std::string(1, (char)std::stoi(p.substr(3, 2), nullptr, 16));
  }
  std::string o;
  for (size_t i = 0; i < p.size();) {
    if (p.compare(i, 3, kSpace) == 0) { o += ' '; i += 3; }
    else o += p[i++];
  }
  return o;
}

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
  std::string o;
  for (int id : ids) {
    if (skip_special && id >= 0 && id < (int)is_special_.size() && is_special_[id]) continue;
    o += token_bytes(id);
  }
  if (!o.empty() && o[0] == ' ') o.erase(0, 1);
  return o;
}

std::string Tokenizer::chat_prompt(const std::string& user, const std::string& system) const {
  std::string s;
  if (!system.empty()) s += "<|system|>\n" + system + "</s>\n";
  s += "<|user|>\n" + user + "</s>\n<|assistant|>\n";
  return s;
}

std::string Tokenizer::chat_prompt(const std::vector<std::pair<std::string, std::string>>& messages) const {
  std::string s;
  for (auto& m : messages) s += "<|" + m.first + "|>\n" + m.second + "</s>\n";
  return s + "<|assistant|>\n";
}

}  // namespace lie
