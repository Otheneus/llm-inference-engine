// lie-ppl: perplexity on a raw text file, llama.cpp method so numbers are
// comparable with `llama-perplexity`: whole text tokenised once (BOS first),
// cut into --ctx sized chunks, chunk[0] = BOS, only the second half of each
// chunk is scored.
//   lie-ppl <model_dir> <text file> [--wtype f16,int8,q4] [--ctx 512] [--chunks N]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "cuda/gpu_model.h"
#include "tokenizer.h"

using namespace lie;

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s <model_dir> <text> [--wtype f16,int8,q4] [--ctx 512] [--chunks N] [--f16-lm-head]\n",
            argv[0]);
    return 1;
  }
  std::string dir = argv[1], path = argv[2], wts = "f16,int8,q4";
  int ctx = 512, max_chunks = 1 << 30;
  bool q_lm = true;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--wtype") wts = argv[++i];
    else if (a == "--ctx") ctx = std::stoi(argv[++i]);
    else if (a == "--chunks") max_chunks = std::stoi(argv[++i]);
    else if (a == "--f16-lm-head") q_lm = false;
  }
  std::ifstream f(path, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  Tokenizer tok(dir + "/tokenizer.json");
  auto t0 = std::chrono::steady_clock::now();
  std::vector<int> ids = tok.encode(ss.str(), true);
  fprintf(stderr, "%zu tokens (tokenised in %.1f s)\n", ids.size(),
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  int n_chunks = std::min((int)ids.size() / ctx, max_chunks);

  std::stringstream wl(wts);
  std::string wt;
  while (std::getline(wl, wt, ',')) {
    GpuOptions opt;
    opt.wtype = parse_weight_type(wt);
    opt.quant_lm_head = q_lm;
    opt.max_slots = 1;
    opt.max_ctx = ctx;
    opt.max_tokens = ctx;
    opt.max_logit_rows = ctx;
    GpuModel m(dir, opt);
    const int V = m.config().vocab;
    std::vector<int> slots(ctx, 0), pos(ctx), rows(ctx);
    std::iota(pos.begin(), pos.end(), 0);
    std::iota(rows.begin(), rows.end(), 0);
    double nll = 0;
    long count = 0;
    auto ts = std::chrono::steady_clock::now();
    for (int c = 0; c < n_chunks; ++c) {
      std::vector<int> chunk(ids.begin() + (size_t)c * ctx, ids.begin() + (size_t)(c + 1) * ctx);
      chunk[0] = tok.bos_id();
      const float* lg = m.forward(chunk.data(), slots.data(), pos.data(), ctx, rows.data(), ctx);
      for (int j = ctx / 2; j < ctx - 1; ++j) {
        const float* l = lg + (size_t)j * V;
        double mx = l[0];
        for (int v = 1; v < V; ++v) mx = std::max(mx, (double)l[v]);
        double se = 0;
        for (int v = 0; v < V; ++v) se += std::exp(l[v] - mx);
        nll += -(l[chunk[j + 1]] - mx - std::log(se));
        ++count;
      }
      if ((c + 1) % 50 == 0) fprintf(stderr, "  [%d/%d] ppl %.4f\n", c + 1, n_chunks, std::exp(nll / count));
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
    printf("%-5s ppl %.4f  (%d chunks x %d ctx, %ld scored tokens, %.1f s, %.0f tok/s prefill)\n", wt.c_str(),
           std::exp(nll / count), n_chunks, ctx, count, secs, n_chunks * (double)ctx / secs);
    fflush(stdout);
  }
  return 0;
}
