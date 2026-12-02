// Continuous-batching scheduler on top of GpuModel.
// Every step packs one token for each decoding sequence plus chunks of
// waiting prompts (chunked prefill) into a single forward() call, so new
// requests join a running batch without stalling the others.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cuda/gpu_model.h"
#include "sampler.h"
#include "tokenizer.h"

namespace lie {

struct Request {
  using clock = std::chrono::steady_clock;
  // input
  std::vector<int> prompt;
  int max_new_tokens = 128;
  SamplingParams sampling;

  // output stream (filled by the engine thread)
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::string> pieces;
  bool done = false;
  std::string finish_reason;  // "eos" | "length" | "cancelled" | "error"
  std::string full_text;
  int n_generated = 0;
  clock::time_point t_submit, t_first, t_done;
  std::atomic<bool> cancelled{false};

  // blocks until a piece or the end is available; false when finished
  bool next_piece(std::string& out);

  // engine-private state
  int slot = -1;
  int n_prefilled = 0;
  int last_token = -1;
  std::string utf8_pending;
  std::unique_ptr<Sampler> sampler;
};

struct EngineOptions {
  int prefill_chunk = 256;  // max prompt tokens per step (bounds decode stalls)
};

struct EngineStats {
  long requests = 0, prompt_tokens = 0, generated_tokens = 0, steps = 0;
  int active = 0, waiting = 0;
};

class Engine {
 public:
  Engine(GpuModel& model, const Tokenizer& tok, const EngineOptions& opt = {});
  ~Engine();
  std::shared_ptr<Request> submit(std::vector<int> prompt, int max_new_tokens, const SamplingParams& sp);
  EngineStats stats();
  const Tokenizer& tokenizer() const { return tok_; }

 private:
  void loop();
  void emit(Request& r, int token);
  void finish(Request& r, const char* reason);

  GpuModel& m_;
  const Tokenizer& tok_;
  EngineOptions opt_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Request>> waiting_;
  std::vector<std::shared_ptr<Request>> active_;
  std::vector<int> free_slots_;
  EngineStats stats_;
  bool stop_ = false;
  std::thread thread_;
};

}  // namespace lie
