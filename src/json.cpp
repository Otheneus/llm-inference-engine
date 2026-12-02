#include "json.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace lie {

struct JsonParser {
  const char* p;
  const char* end;

  [[noreturn]] void fail(const char* what) {
    throw std::runtime_error(std::string("json parse error: ") + what);
  }
  void ws() {
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
  }
  static void put_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
      out += (char)cp;
    } else if (cp < 0x800) {
      out += (char)(0xC0 | (cp >> 6));
      out += (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += (char)(0xE0 | (cp >> 12));
      out += (char)(0x80 | ((cp >> 6) & 0x3F));
      out += (char)(0x80 | (cp & 0x3F));
    } else {
      out += (char)(0xF0 | (cp >> 18));
      out += (char)(0x80 | ((cp >> 12) & 0x3F));
      out += (char)(0x80 | ((cp >> 6) & 0x3F));
      out += (char)(0x80 | (cp & 0x3F));
    }
  }
  uint32_t hex4() {
    if (end - p < 4) fail("bad \\u");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = *p++;
      v <<= 4;
      if (c >= '0' && c <= '9') v |= c - '0';
      else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
      else fail("bad hex");
    }
    return v;
  }
  std::string string() {
    if (*p != '"') fail("expected string");
    ++p;
    std::string out;
    while (p < end && *p != '"') {
      char c = *p++;
      if (c != '\\') { out += c; continue; }
      if (p >= end) fail("eof in escape");
      char e = *p++;
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          uint32_t cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && p + 1 < end && p[0] == '\\' && p[1] == 'u') {
            p += 2;
            uint32_t lo = hex4();
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          put_utf8(out, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
    if (p >= end) fail("unterminated string");
    ++p;
    return out;
  }
  Json value() {
    ws();
    if (p >= end) fail("unexpected eof");
    Json j;
    char c = *p;
    if (c == '{') {
      ++p;
      j.type_ = Json::Object;
      ws();
      if (*p == '}') { ++p; return j; }
      for (;;) {
        ws();
        std::string k = string();
        ws();
        if (*p != ':') fail("expected :");
        ++p;
        j.obj_.emplace_back(std::move(k), value());
        ws();
        if (*p == ',') { ++p; continue; }
        if (*p == '}') { ++p; break; }
        fail("expected , or }");
      }
    } else if (c == '[') {
      ++p;
      j.type_ = Json::Array;
      ws();
      if (*p == ']') { ++p; return j; }
      for (;;) {
        j.arr_.push_back(value());
        ws();
        if (*p == ',') { ++p; continue; }
        if (*p == ']') { ++p; break; }
        fail("expected , or ]");
      }
    } else if (c == '"') {
      j.type_ = Json::String;
      j.str_ = string();
    } else if (c == 't' && end - p >= 4 && !strncmp(p, "true", 4)) {
      p += 4; j.type_ = Json::Bool; j.b_ = true;
    } else if (c == 'f' && end - p >= 5 && !strncmp(p, "false", 5)) {
      p += 5; j.type_ = Json::Bool; j.b_ = false;
    } else if (c == 'n' && end - p >= 4 && !strncmp(p, "null", 4)) {
      p += 4;
    } else {
      char* e = nullptr;
      std::string tmp(p, std::min<size_t>(64, end - p));
      double v = strtod(tmp.c_str(), &e);
      if (e == tmp.c_str()) fail("bad value");
      p += (e - tmp.c_str());
      j.type_ = Json::Number;
      j.num_ = v;
    }
    return j;
  }
};

Json Json::parse(const std::string& s) {
  JsonParser ps{s.data(), s.data() + s.size()};
  Json j = ps.value();
  return j;
}

bool Json::has(const std::string& k) const {
  if (type_ != Object) return false;
  for (auto& kv : obj_)
    if (kv.first == k) return true;
  return false;
}

const Json& Json::operator[](const std::string& k) const {
  check(Object);
  for (auto& kv : obj_)
    if (kv.first == k) return kv.second;
  throw std::runtime_error("json: missing key " + k);
}

std::string json_quote(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          snprintf(buf, sizeof buf, "\\u%04x", c);
          o += buf;
        } else {
          o += (char)c;
        }
    }
  }
  return o + "\"";
}

}  // namespace lie
