// lie-bench: time-to-first-token, decode speed, batched throughput, memory.
//   lie-bench <model_dir> [--wtype f16,int8,q4] [--prompt 128,512] [--gen 128]
//             [--batch 1,4,8] [--reps 5] [--profile] [--json out.jsonl] [--no-graphs]
// Decode always runs exactly --gen steps (EOS is ignored) on greedy tokens.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "cuda/gpu_model.h"
#include "sampler.h"

using namespace lie;
using clk = std::chrono::steady_clock;

static std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> o;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, ',')) o.push_back(x);
  return o;
}
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <model_dir> [--wtype f16,int8,q4] [--prompt 128,512] [--gen 128] [--batch 1,4,8] "
                    "[--reps 5] [--profile] [--json file] [--no-graphs]\n", argv[0]);
    return 1;
  }
  std::string dir = argv[1], json_path;
  std::vector<std::string> wtypes = {"f16", "int8", "q4"};
  std::vector<int> prompts = {128, 512}, batches = {1, 4, 8};
  int gen = 128, reps = 5;
  bool profile = false, graphs = true;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    auto ints = [&](const std::string& s) {
      std::vector<int> v;
      for (auto& x : split(s)) v.push_back(std::stoi(x));
      return v;
    };
    if (a == "--wtype") wtypes = split(next());
    else if (a == "--prompt") prompts = ints(next());
    else if (a == "--batch") batches = ints(next());
    else if (a == "--gen") gen = std::stoi(next());
    else if (a == "--reps") reps = std::stoi(next());
    else if (a == "--profile") profile = true;
    else if (a == "--json") json_path = next();
    else if (a == "--no-graphs") graphs = false;
  }
  std::ofstream js;
  if (!json_path.empty()) js.open(json_path, std::ios::app);
  int max_batch = *std::max_element(batches.begin(), batches.end());
  int max_prompt = *std::max_element(prompts.begin(), prompts.end());

  for (auto& wt : wtypes) {
    GpuOptions opt;
    opt.wtype = parse_weight_type(wt);
    opt.max_slots = max_batch;
    opt.max_ctx = std::min(2048, max_prompt + gen + 8);
    opt.max_tokens = 512;
    opt.max_logit_rows = std::max(max_batch, 1);
    opt.profile = profile;
    opt.cuda_graphs = graphs && !profile;
    size_t free0, total;
    cudaMemGetInfo(&free0, &total);
    GpuModel m(dir, opt);
    size_t free1;
    cudaMemGetInfo(&free1, &total);
    const int V = m.config().vocab;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> tokd(100, V - 1);
    printf("\n== %s: weights %.0f MB, KV cache %.0f MB, workspace %.0f MB, GPU memory used by engine %.0f MB\n",
           wt.c_str(), m.weight_bytes() / 1e6, m.kv_bytes() / 1e6, m.workspace_bytes() / 1e6, (free0 - free1) / 1e6);

    auto prefill = [&](int slot, const std::vector<int>& ids) {
      const float* lg = nullptr;
      for (int s = 0; s < (int)ids.size(); s += opt.max_tokens) {
        int c = std::min(opt.max_tokens, (int)ids.size() - s);
        std::vector<int> slots(c, slot), pos(c);
        std::iota(pos.begin(), pos.end(), s);
        int row = c - 1;
        lg = m.forward(&ids[s], slots.data(), pos.data(), c, &row, 1);
      }
      return argmax(lg, V);
    };

    for (int P : prompts) {
      for (int B : batches) {
        std::vector<double> ttft, dec;
        for (int r = 0; r < reps + 1; ++r) {  // first rep is warm-up
          std::vector<int> next(B), pos(B), slots(B), rows(B);
          double t_first = 0;
          for (int b = 0; b < B; ++b) {
            std::vector<int> ids(P);
            for (auto& x : ids) x = tokd(rng);
            ids[0] = 1;
            auto t0 = clk::now();
            next[b] = prefill(b, ids);
            if (b == 0) t_first = std::chrono::duration<double>(clk::now() - t0).count();
            pos[b] = P;
            slots[b] = b;
            rows[b] = b;
          }
          auto t1 = clk::now();
          for (int g = 0; g < gen; ++g) {
            const float* lg = m.forward(next.data(), slots.data(), pos.data(), B, rows.data(), B);
            for (int b = 0; b < B; ++b) {
              next[b] = argmax(lg + (size_t)b * V, V);
              pos[b]++;
            }
          }
          double dt = std::chrono::duration<double>(clk::now() - t1).count();
          if (r > 0) {
            ttft.push_back(t_first);
            dec.push_back(gen * B / dt);
          }
        }
        double tt = median(ttft), d = median(dec);
        printf("prompt %4d  batch %d | TTFT %7.2f ms (prefill %6.0f tok/s) | decode %7.1f tok/s total, %6.1f tok/s "
               "per seq\n",
               P, B, tt * 1e3, P / tt, d, d / B);
        if (js)
          js << "{\"engine\":\"lie\",\"wtype\":\"" << wt << "\",\"prompt\":" << P << ",\"batch\":" << B
             << ",\"gen\":" << gen << ",\"ttft_ms\":" << tt * 1e3 << ",\"prefill_tok_s\":" << P / tt
             << ",\"decode_tok_s\":" << d << ",\"weights_mb\":" << m.weight_bytes() / 1e6
             << ",\"gpu_mem_mb\":" << (free0 - free1) / 1e6 << "}\n";
      }
    }
    if (profile) {
      double total = 0;
      for (auto& kv : m.profile()) total += kv.second.first;
      printf("%-14s %10s %8s %9s %7s\n", "kernel group", "total ms", "calls", "us/call", "share");
      std::vector<std::pair<std::string, std::pair<double, long>>> v(m.profile().begin(), m.profile().end());
      std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second.first > b.second.first; });
      for (auto& kv : v)
        printf("%-14s %10.1f %8ld %9.1f %6.1f%%\n", kv.first.c_str(), kv.second.first, kv.second.second,
               1e3 * kv.second.first / kv.second.second, 100 * kv.second.first / total);
    }
  }
  return 0;
}
