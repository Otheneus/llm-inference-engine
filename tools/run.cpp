// lie-run: generate text with the CUDA engine.
//   lie-run <model_dir> "<prompt>" [-n 128] [--wtype f16|int8|q4] [--chat]
//           [--temp 0.7] [--top-p 0.9] [--seed 1] [--dump dir] [--profile] [--no-graphs]
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>

#include "cuda/gpu_model.h"
#include "sampler.h"
#include "tokenizer.h"

using namespace lie;
using clk = std::chrono::steady_clock;

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr,
            "usage: %s <model_dir> <prompt> [-n N] [--wtype f16|int8|q4] [--chat] [--temp T] [--top-p P] "
            "[--seed S] [--dump dir] [--profile] [--no-graphs]\n",
            argv[0]);
    return 1;
  }
  std::string dir = argv[1], prompt = argv[2], dump_dir;
  int n = 128;
  bool chat = false;
  GpuOptions opt;
  opt.max_slots = 1;
  SamplingParams sp;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (a == "-n") n = std::stoi(next());
    else if (a == "--wtype") opt.wtype = parse_weight_type(next());
    else if (a == "--chat") chat = true;
    else if (a == "--temp") sp.temperature = std::stof(next());
    else if (a == "--top-p") sp.top_p = std::stof(next());
    else if (a == "--top-k") sp.top_k = std::stoi(next());
    else if (a == "--seed") sp.seed = std::stoull(next());
    else if (a == "--dump") dump_dir = next();
    else if (a == "--profile") opt.profile = true;
    else if (a == "--no-graphs") opt.cuda_graphs = false;
    else if (a == "--f16-lm-head") opt.quant_lm_head = false;
  }
  Tokenizer tok(dir + "/tokenizer.json");
  auto t0 = clk::now();
  GpuModel m(dir, opt);
  fprintf(stderr, "loaded %s weights (%.0f MB) + KV cache (%.0f MB) in %.1f s\n", weight_type_name(opt.wtype),
          m.weight_bytes() / 1e6, m.kv_bytes() / 1e6, std::chrono::duration<double>(clk::now() - t0).count());

  std::vector<int> ids = tok.encode(chat ? tok.chat_prompt(prompt) : prompt);
  const int V = m.config().vocab;
  DumpFn dump;
  if (!dump_dir.empty()) {
    dump = [&](const std::string& name, const float* d, int r, int c) {
      std::ofstream f(dump_dir + "/" + name + ".bin", std::ios::binary);
      int32_t hdr[2] = {r, c};
      f.write((const char*)hdr, 8);
      f.write((const char*)d, (size_t)r * c * 4);
    };
    std::ofstream f(dump_dir + "/tokens.txt");
    for (int id : ids) f << id << "\n";
  }

  // prefill in chunks of max_tokens
  int T = (int)ids.size();
  const float* logits = nullptr;
  auto tp = clk::now();
  for (int s = 0; s < T; s += opt.max_tokens) {
    int c = std::min(opt.max_tokens, T - s);
    std::vector<int> slots(c, 0), pos(c);
    std::iota(pos.begin(), pos.end(), s);
    std::vector<int> rows;
    if (dump) { rows.resize(c); std::iota(rows.begin(), rows.end(), 0); }
    else rows = {c - 1};
    logits = m.forward(&ids[s], slots.data(), pos.data(), c, rows.data(), (int)rows.size(), dump);
    if (dump) logits += (size_t)(c - 1) * V;
  }
  double ttft = std::chrono::duration<double>(clk::now() - tp).count();

  Sampler sampler(sp);
  std::vector<int> out;
  int pos = T, slot = 0, row = 0;
  auto td = clk::now();
  for (int i = 0; i < n && pos < m.options().max_ctx; ++i) {
    int next = sampler.sample(logits, V);
    if (next == tok.eos_id()) break;
    out.push_back(next);
    printf("%s", tok.token_bytes(next).c_str());
    fflush(stdout);
    if (i + 1 == n) break;
    logits = m.forward(&next, &slot, &pos, 1, &row, 1);
    ++pos;
  }
  double dt = std::chrono::duration<double>(clk::now() - td).count();
  printf("\n");
  fprintf(stderr, "prompt %d tok: %.1f ms (%.0f tok/s) | decode %zu tok: %.1f tok/s\n", T, ttft * 1e3, T / ttft,
          out.size(), out.size() > 1 ? (out.size() - 1) / dt : 0.0);
  if (opt.profile) {
    double total = 0;
    for (auto& kv : m.profile()) total += kv.second.first;
    fprintf(stderr, "%-14s %10s %8s %7s\n", "kernel", "total ms", "calls", "share");
    for (auto& kv : m.profile())
      fprintf(stderr, "%-14s %10.2f %8ld %6.1f%%\n", kv.first.c_str(), kv.second.first, kv.second.second,
              100 * kv.second.first / total);
  }
  return 0;
}
