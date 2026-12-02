// lie-server: HTTP server with continuous batching and token streaming.
//   lie-server <model_dir> [--host 127.0.0.1] [--port 8080] [--wtype f16|int8|q4]
//              [--max-batch 8] [--ctx 2048] [--prefill-chunk 256]
#include <cstdio>
#include <string>

#include "engine.h"
#include "http_server.h"

using namespace lie;

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr,
            "usage: %s <model_dir> [--host H] [--port P] [--wtype f16|int8|q4] [--max-batch N] [--ctx N] "
            "[--prefill-chunk N]\n",
            argv[0]);
    return 1;
  }
  std::string dir = argv[1], host = "127.0.0.1";
  int port = 8080;
  GpuOptions opt;
  EngineOptions eopt;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (a == "--host") host = next();
    else if (a == "--port") port = std::stoi(next());
    else if (a == "--wtype") opt.wtype = parse_weight_type(next());
    else if (a == "--max-batch") opt.max_slots = std::stoi(next());
    else if (a == "--ctx") opt.max_ctx = std::stoi(next());
    else if (a == "--prefill-chunk") eopt.prefill_chunk = std::stoi(next());
  }
  opt.max_logit_rows = opt.max_slots;
  opt.max_tokens = std::max(eopt.prefill_chunk + opt.max_slots, 64);
  Tokenizer tok(dir + "/tokenizer.json");
  GpuModel model(dir, opt);
  fprintf(stderr, "model ready: %s weights %.0f MB, KV cache %.0f MB (%d slots x %d tokens)\n",
          weight_type_name(opt.wtype), model.weight_bytes() / 1e6, model.kv_bytes() / 1e6, opt.max_slots,
          model.options().max_ctx);
  Engine engine(model, tok, eopt);
  HttpServer(engine, host, port).serve_forever();
  return 0;
}
