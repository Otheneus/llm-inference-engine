#include "engine.h"

#include <algorithm>
#include <cstdio>

namespace lie {

bool Request::next_piece(std::string& out) {
  std::unique_lock<std::mutex> lk(mu);
  cv.wait(lk, [&] { return !pieces.empty() || done; });
  if (!pieces.empty()) {
    out = std::move(pieces.front());
    pieces.pop_front();
    return true;
  }
  return false;
}

Engine::Engine(GpuModel& m, const Tokenizer& tok, const EngineOptions& opt) : m_(m), tok_(tok), opt_(opt) {
  for (int s = m_.options().max_slots - 1; s >= 0; --s) free_slots_.push_back(s);
  thread_ = std::thread([this] { loop(); });
}

Engine::~Engine() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  thread_.join();
}

std::shared_ptr<Request> Engine::submit(std::vector<int> prompt, int max_new, const SamplingParams& sp) {
  auto r = std::make_shared<Request>();
  int ctx = m_.options().max_ctx;
  if ((int)prompt.size() >= ctx) prompt.erase(prompt.begin() + 1, prompt.end() - (ctx / 2));  // keep BOS + tail
  r->prompt = std::move(prompt);
  r->max_new_tokens = std::max(1, max_new);
  r->sampling = sp;
  r->sampler = std::make_unique<Sampler>(sp);
  r->t_submit = Request::clock::now();
  {
    std::lock_guard<std::mutex> lk(mu_);
    waiting_.push_back(r);
    stats_.requests++;
    stats_.prompt_tokens += (long)r->prompt.size();
  }
  cv_.notify_all();
  return r;
}

EngineStats Engine::stats() {
  std::lock_guard<std::mutex> lk(mu_);
  EngineStats s = stats_;
  s.active = (int)active_.size();
  s.waiting = (int)waiting_.size();
  return s;
}

static size_t utf8_complete_prefix(const std::string& s) {
  // length of the longest prefix that does not end inside a UTF-8 sequence
  size_t n = s.size(), i = n;
  int back = 0;
  while (i > 0 && back < 4) {
    unsigned char c = s[i - 1];
    if ((c & 0xC0) != 0x80) {  // lead or ascii byte
      size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
      return (n - (i - 1)) >= need ? n : i - 1;
    }
    --i;
    ++back;
  }
  return n;
}

void Engine::emit(Request& r, int token) {
  r.utf8_pending += tok_.token_bytes(token);
  size_t k = utf8_complete_prefix(r.utf8_pending);
  std::string piece = r.utf8_pending.substr(0, k);
  r.utf8_pending.erase(0, k);
  std::lock_guard<std::mutex> lk(r.mu);
  if (r.n_generated == 0) r.t_first = Request::clock::now();
  r.n_generated++;
  if (!piece.empty()) {
    r.full_text += piece;
    r.pieces.push_back(std::move(piece));
  }
  r.cv.notify_all();
}

void Engine::finish(Request& r, const char* reason) {
  std::lock_guard<std::mutex> lk(r.mu);
  if (!r.utf8_pending.empty()) {
    r.full_text += r.utf8_pending;
    r.pieces.push_back(r.utf8_pending);
    r.utf8_pending.clear();
  }
  r.done = true;
  r.finish_reason = reason;
  r.t_done = Request::clock::now();
  r.cv.notify_all();
}

void Engine::loop() {
  const int V = m_.config().vocab;
  const int max_tokens = m_.options().max_tokens;
  const int max_rows = m_.options().max_logit_rows;
  const int ctx = m_.options().max_ctx;
  std::vector<int> toks, slots, pos, rows;
  std::vector<Request*> row_req;

  for (;;) {
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return stop_ || !waiting_.empty() || !active_.empty(); });
      if (stop_) break;
      // admit waiting requests into free KV slots
      while (!waiting_.empty() && !free_slots_.empty()) {
        auto r = waiting_.front();
        waiting_.pop_front();
        r->slot = free_slots_.back();
        free_slots_.pop_back();
        active_.push_back(r);
      }
    }

    // drop cancelled requests
    for (auto& r : active_)
      if (r->cancelled && r->slot >= 0) {
        finish(*r, "cancelled");
      }

    toks.clear();
    slots.clear();
    pos.clear();
    rows.clear();
    row_req.clear();
    // 1) one token for every sequence that is decoding
    for (auto& r : active_) {
      if (r->done || r->n_prefilled < (int)r->prompt.size()) continue;
      int p = (int)r->prompt.size() + r->n_generated - 1;
      rows.push_back((int)toks.size());
      row_req.push_back(r.get());
      toks.push_back(r->last_token);
      slots.push_back(r->slot);
      pos.push_back(p);
    }
    // 2) prompt chunks, oldest first, within the token budget
    int budget = std::min(max_tokens, (int)toks.size() + opt_.prefill_chunk) - (int)toks.size();
    for (auto& r : active_) {
      if (r->done || budget <= 0) continue;
      int left = (int)r->prompt.size() - r->n_prefilled;
      if (left <= 0) continue;
      int n = std::min(left, budget);
      if (n == left && (int)rows.size() >= max_rows) continue;  // no logits row free this step
      for (int i = 0; i < n; ++i) {
        toks.push_back(r->prompt[r->n_prefilled + i]);
        slots.push_back(r->slot);
        pos.push_back(r->n_prefilled + i);
      }
      r->n_prefilled += n;
      budget -= n;
      if (r->n_prefilled == (int)r->prompt.size()) {
        rows.push_back((int)toks.size() - 1);
        row_req.push_back(r.get());
      }
    }

    if (!toks.empty()) {
      const float* logits = nullptr;
      try {
        logits = m_.forward(toks.data(), slots.data(), pos.data(), (int)toks.size(), rows.data(), (int)rows.size());
      } catch (const std::exception& e) {
        fprintf(stderr, "engine: forward failed: %s\n", e.what());
        for (auto& r : active_) finish(*r, "error");
      }
      if (logits) {
        // sampling is per request (own RNG), so rows can run in parallel
        std::vector<int> picked(row_req.size());
#pragma omp parallel for schedule(static, 1) if (row_req.size() > 1)
        for (int i = 0; i < (int)row_req.size(); ++i)
          picked[i] = row_req[i]->sampler->sample(logits + (size_t)i * V, V);
        for (size_t i = 0; i < row_req.size(); ++i) {
          Request& r = *row_req[i];
          int t = picked[i];
          if (t == tok_.eos_id()) {
            finish(r, "eos");
            continue;
          }
          r.last_token = t;
          emit(r, t);
          int next_pos = (int)r.prompt.size() + r.n_generated - 1;
          if (r.n_generated >= r.max_new_tokens || next_pos >= ctx) finish(r, "length");
        }
      }
      std::lock_guard<std::mutex> lk(mu_);
      stats_.steps++;
      stats_.generated_tokens += (long)row_req.size();
    }

    // release finished slots
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = active_.begin(); it != active_.end();) {
      bool d;
      {
        std::lock_guard<std::mutex> rl((*it)->mu);
        d = (*it)->done;
      }
      if (d) {
        free_slots_.push_back((*it)->slot);
        (*it)->slot = -1;
        it = active_.erase(it);
      } else {
        ++it;
      }
    }
  }
  for (auto& r : active_) finish(*r, "cancelled");
  for (auto& r : waiting_) finish(*r, "cancelled");
}

}  // namespace lie
