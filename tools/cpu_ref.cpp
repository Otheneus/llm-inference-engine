// lie-cpu: run the fp32 C++ reference model.
//   lie-cpu <model_dir> "<prompt>" [-n 32] [--dump dir] [--chat]
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

#include "cpu_model.h"
#include "sampler.h"
#include "tokenizer.h"

using namespace lie;

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s <model_dir> <prompt> [-n N] [--dump dir] [--chat]\n", argv[0]);
    return 1;
  }
  std::string dir = argv[1], prompt = argv[2], dump_dir;
  int n = 32;
  bool chat = false;
  for (int i = 3; i < argc; ++i) {
    if (!strcmp(argv[i], "-n") && i + 1 < argc) n = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump_dir = argv[++i];
    else if (!strcmp(argv[i], "--chat")) chat = true;
  }
  Tokenizer tok(dir + "/tokenizer.json");
  auto t0 = std::chrono::steady_clock::now();
  CpuModel m(dir);
  auto t1 = std::chrono::steady_clock::now();
  fprintf(stderr, "loaded in %.1f s\n", std::chrono::duration<double>(t1 - t0).count());

  std::vector<int> ids = tok.encode(chat ? tok.chat_prompt(prompt) : prompt);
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
  auto logits = m.forward(ids, 0, false, dump);
  int vocab = m.config().vocab;
  std::vector<int> out;
  int pos = (int)ids.size();
  auto t2 = std::chrono::steady_clock::now();
  for (int i = 0; i < n; ++i) {
    int next = argmax(logits.data(), vocab);
    if (next == tok.eos_id()) break;
    out.push_back(next);
    printf("%s", tok.token_bytes(next).c_str());
    fflush(stdout);
    logits = m.forward({next}, pos++);
  }
  auto t3 = std::chrono::steady_clock::now();
  printf("\n");
  fprintf(stderr, "prompt %zu tok, generated %zu tok, %.2f tok/s (cpu fp32)\n", ids.size(), out.size(),
          out.size() / std::chrono::duration<double>(t3 - t2).count());
  return 0;
}
