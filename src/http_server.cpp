#include "http_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <ctime>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <thread>

#include "json.h"

namespace lie {

static const char* kIndexHtml = R"HTML(<!doctype html>
<html><head><meta charset="utf-8"><title>lie - LLM inference engine</title>
<style>body{font:15px system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 16px}
textarea{width:100%;height:80px;font:inherit}#out{white-space:pre-wrap;border:1px solid #ccc;padding:12px;
min-height:120px;margin-top:12px}#stats{color:#666;font-size:13px;margin-top:6px}</style></head>
<body><h2>lie &mdash; streaming demo</h2>
<textarea id="p">Explain the KV cache of a transformer in two sentences.</textarea>
<div><label>max tokens <input id="n" type="number" value="200" style="width:70px"></label>
<label>temperature <input id="t" type="number" step="0.1" value="0.7" style="width:60px"></label>
<button id="go">Generate</button></div>
<div id="out"></div><div id="stats"></div>
<script>
document.getElementById('go').onclick = async () => {
  const out = document.getElementById('out'), st = document.getElementById('stats');
  out.textContent = ''; st.textContent = '';
  const r = await fetch('/generate', {method: 'POST', body: JSON.stringify({
    prompt: document.getElementById('p').value, chat: true, stream: true,
    max_tokens: +document.getElementById('n').value, temperature: +document.getElementById('t').value})});
  const rd = r.body.getReader(), dec = new TextDecoder(); let buf = '';
  for (;;) {
    const {value, done} = await rd.read(); if (done) break;
    buf += dec.decode(value, {stream: true});
    let i; while ((i = buf.indexOf('\n\n')) >= 0) {
      const line = buf.slice(0, i); buf = buf.slice(i + 2);
      if (!line.startsWith('data: ')) continue;
      const m = JSON.parse(line.slice(6));
      if (m.text !== undefined) out.textContent += m.text;
      if (m.done) st.textContent = `${m.completion_tokens} tokens, first token ${m.ttft_ms.toFixed(1)} ms, ` +
                                   `${m.tokens_per_s.toFixed(1)} tok/s, finish: ${m.finish_reason}`;
    }
  }
};
</script></body></html>)HTML";

HttpServer::HttpServer(Engine& e, const std::string& host, int port) : engine_(e), host_(host), port_(port) {}

static bool send_all(int fd, const std::string& s) {
  size_t off = 0;
  while (off < s.size()) {
    ssize_t n = send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
    if (n <= 0) return false;
    off += (size_t)n;
  }
  return true;
}

static std::string response(int code, const char* status, const std::string& ctype, const std::string& body) {
  std::ostringstream o;
  o << "HTTP/1.1 " << code << " " << status << "\r\nContent-Type: " << ctype
    << "\r\nContent-Length: " << body.size() << "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
    << body;
  return o.str();
}

static std::string done_json(Request& r) {
  using namespace std::chrono;
  double ttft = r.n_generated ? duration<double, std::milli>(r.t_first - r.t_submit).count() : 0;
  double gen_s = duration<double>(r.t_done - r.t_first).count();
  double tps = r.n_generated > 1 && gen_s > 0 ? (r.n_generated - 1) / gen_s : 0;
  std::ostringstream o;
  o << "\"finish_reason\":" << json_quote(r.finish_reason) << ",\"prompt_tokens\":" << r.prompt.size()
    << ",\"completion_tokens\":" << r.n_generated << ",\"ttft_ms\":" << ttft << ",\"tokens_per_s\":" << tps;
  return o.str();
}

// OpenAI-style chat completions (subset): messages, max_tokens, temperature,
// top_p, seed, stream. Streams chat.completion.chunk events then [DONE].
void HttpServer::chat_completions(int fd, const std::string& body) {
  Json j;
  std::vector<std::pair<std::string, std::string>> msgs;
  try {
    j = Json::parse(body);
    for (auto& m : j["messages"].arr()) msgs.push_back({m["role"].str(), m["content"].str()});
    if (msgs.empty()) throw std::runtime_error("messages is empty");
  } catch (const std::exception& e) {
    send_all(fd, response(400, "Bad Request", "application/json",
                          "{\"error\":{\"message\":" + json_quote(e.what()) + "}}"));
    return;
  }
  const Tokenizer& tok = engine_.tokenizer();
  SamplingParams sp;
  sp.temperature = (float)j.get("temperature", 1.0);
  sp.top_p = (float)j.get("top_p", 1.0);
  sp.seed = (uint64_t)j.get("seed", (double)std::chrono::steady_clock::now().time_since_epoch().count());
  int max_tokens = (int)j.get("max_tokens", j.get("max_completion_tokens", 256.0));
  bool stream = j.get_bool("stream", false);
  auto r = engine_.submit(tok.encode(tok.chat_prompt(msgs)), max_tokens, sp);
  static std::atomic<long> counter{0};
  std::string head = "{\"id\":\"chatcmpl-lie-" + std::to_string(++counter) + "\",\"created\":" +
                     std::to_string((long)time(nullptr)) + ",\"model\":\"lie\",";
  auto chunk = [&](const std::string& delta, const std::string& fin) {
    return "data: " + head + "\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":" + delta +
           ",\"finish_reason\":" + fin + "}]}\n\n";
  };
  if (stream) {
    bool ok = send_all(fd,
                       "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                       "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
    ok = ok && send_all(fd, chunk("{\"role\":\"assistant\"}", "null"));
    std::string piece;
    while (ok && r->next_piece(piece)) ok = send_all(fd, chunk("{\"content\":" + json_quote(piece) + "}", "null"));
    if (!ok) {
      r->cancelled = true;
      return;
    }
    std::string fin = r->finish_reason == "length" ? "\"length\"" : "\"stop\"";
    send_all(fd, chunk("{}", fin) + "data: [DONE]\n\n");
  } else {
    std::string piece;
    while (r->next_piece(piece)) {
    }
    std::ostringstream o;
    o << head << "\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
      << "\"content\":" << json_quote(r->full_text) << "},\"finish_reason\":\""
      << (r->finish_reason == "length" ? "length" : "stop") << "\"}],\"usage\":{\"prompt_tokens\":"
      << r->prompt.size() << ",\"completion_tokens\":" << r->n_generated
      << ",\"total_tokens\":" << r->prompt.size() + r->n_generated << "}}";
    send_all(fd, response(200, "OK", "application/json", o.str()));
  }
}

void HttpServer::handle(int fd) {
  std::string req;
  char buf[8192];
  size_t hdr_end = std::string::npos;
  while (hdr_end == std::string::npos) {
    ssize_t n = recv(fd, buf, sizeof buf, 0);
    if (n <= 0) { close(fd); return; }
    req.append(buf, n);
    hdr_end = req.find("\r\n\r\n");
    if (req.size() > (1 << 20)) { close(fd); return; }
  }
  std::string head = req.substr(0, hdr_end);
  std::string body = req.substr(hdr_end + 4);
  size_t clen = 0;
  {
    std::string lower = head;
    for (auto& c : lower) c = (char)tolower(c);
    size_t p = lower.find("content-length:");
    if (p != std::string::npos) clen = std::stoul(lower.substr(p + 15));
  }
  while (body.size() < clen) {
    ssize_t n = recv(fd, buf, sizeof buf, 0);
    if (n <= 0) break;
    body.append(buf, n);
  }
  std::istringstream hs(head);
  std::string method, path;
  hs >> method >> path;

  if (method == "OPTIONS") {
    send_all(fd, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, "
                 "POST\r\nAccess-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n\r\n");
  } else if (method == "GET" && path == "/") {
    send_all(fd, response(200, "OK", "text/html; charset=utf-8", kIndexHtml));
  } else if (method == "GET" && path == "/health") {
    send_all(fd, response(200, "OK", "application/json", "{\"status\":\"ok\"}"));
  } else if (method == "GET" && path == "/stats") {
    EngineStats s = engine_.stats();
    std::ostringstream o;
    o << "{\"requests\":" << s.requests << ",\"active\":" << s.active << ",\"waiting\":" << s.waiting
      << ",\"prompt_tokens\":" << s.prompt_tokens << ",\"generated_tokens\":" << s.generated_tokens
      << ",\"steps\":" << s.steps << "}";
    send_all(fd, response(200, "OK", "application/json", o.str()));
  } else if (method == "POST" && path == "/v1/chat/completions") {
    chat_completions(fd, body);
  } else if (method == "POST" && path == "/generate") {
    Json j;
    try {
      j = Json::parse(body);
      if (!j.is_object() || !j["prompt"].is_string()) throw std::runtime_error("prompt must be a string");
    } catch (const std::exception& e) {
      send_all(fd, response(400, "Bad Request", "application/json",
                            "{\"error\":" + json_quote(e.what()) + "}"));
      close(fd);
      return;
    }
    const Tokenizer& tok = engine_.tokenizer();
    std::string prompt = j["prompt"].str();
    if (j.get_bool("chat", false)) prompt = tok.chat_prompt(prompt, j.get("system", std::string()));
    SamplingParams sp;
    sp.temperature = (float)j.get("temperature", 0.0);
    sp.top_p = (float)j.get("top_p", 1.0);
    sp.top_k = (int)j.get("top_k", 0.0);
    sp.seed = (uint64_t)j.get("seed", (double)std::chrono::steady_clock::now().time_since_epoch().count());
    int max_tokens = (int)j.get("max_tokens", 128.0);
    bool stream = j.get_bool("stream", true);
    auto r = engine_.submit(tok.encode(prompt), max_tokens, sp);
    if (stream) {
      bool ok = send_all(fd,
                         "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                         "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
      std::string piece;
      while (ok && r->next_piece(piece)) ok = send_all(fd, "data: {\"text\":" + json_quote(piece) + "}\n\n");
      if (!ok) {
        r->cancelled = true;  // client went away: free the slot
      } else {
        send_all(fd, "data: {\"done\":true," + done_json(*r) + "}\n\n");
      }
    } else {
      std::string piece;
      while (r->next_piece(piece)) {
      }
      send_all(fd, response(200, "OK", "application/json",
                            "{\"text\":" + json_quote(r->full_text) + "," + done_json(*r) + "}"));
    }
  } else {
    send_all(fd, response(404, "Not Found", "application/json", "{\"error\":\"not found\"}"));
  }
  close(fd);
}

void HttpServer::serve_forever() {
  signal(SIGPIPE, SIG_IGN);
  int s = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)port_);
  inet_pton(AF_INET, host_.c_str(), &addr.sin_addr);
  if (bind(s, (sockaddr*)&addr, sizeof addr) != 0) {
    perror("bind");
    return;
  }
  listen(s, 128);
  fprintf(stderr, "listening on http://%s:%d\n", host_.c_str(), port_);
  for (;;) {
    int c = accept(s, nullptr, nullptr);
    if (c < 0) continue;
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    std::thread([this, c] { handle(c); }).detach();
  }
}

}  // namespace lie
