// Minimal HTTP/1.1 server (POSIX sockets, one thread per connection) that
// streams tokens from the Engine as Server-Sent Events.
//
//   POST /generate  {"prompt": "...", "max_tokens": 128, "temperature": 0.7,
//                    "top_p": 0.95, "top_k": 0, "seed": 1, "chat": true, "stream": true}
//   POST /v1/chat/completions   (OpenAI-compatible subset)
//   GET  /health    GET /stats    GET /  (tiny browser demo page)
#pragma once
#include <string>

#include "engine.h"

namespace lie {

class HttpServer {
 public:
  HttpServer(Engine& engine, const std::string& host, int port);
  void serve_forever();

 private:
  void handle(int fd);
  void chat_completions(int fd, const std::string& body);
  Engine& engine_;
  std::string host_;
  int port_;
};

}  // namespace lie
