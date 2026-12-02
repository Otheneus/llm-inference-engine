// Tiny JSON parser/writer. Enough for config.json, tokenizer.json,
// safetensors headers and HTTP request bodies.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace lie {

class Json {
 public:
  enum Type { Null, Bool, Number, String, Array, Object };

  Json() = default;
  static Json parse(const std::string& s);

  Type type() const { return type_; }
  bool is_null() const { return type_ == Null; }
  bool is_object() const { return type_ == Object; }
  bool is_array() const { return type_ == Array; }
  bool is_string() const { return type_ == String; }
  bool is_number() const { return type_ == Number; }

  double num() const { check(Number); return num_; }
  int64_t i64() const { return (int64_t)num(); }
  bool boolean() const { check(Bool); return b_; }
  const std::string& str() const { check(String); return str_; }
  const std::vector<Json>& arr() const { check(Array); return arr_; }
  const std::vector<std::pair<std::string, Json>>& obj() const { check(Object); return obj_; }

  bool has(const std::string& k) const;
  const Json& operator[](const std::string& k) const;  // throws if missing
  const Json& operator[](size_t i) const { return arr().at(i); }
  size_t size() const { return type_ == Array ? arr_.size() : obj_.size(); }

  // value-or-default helpers
  double get(const std::string& k, double d) const { return has(k) && !(*this)[k].is_null() ? (*this)[k].num() : d; }
  std::string get(const std::string& k, const std::string& d) const { return has(k) && (*this)[k].is_string() ? (*this)[k].str() : d; }
  bool get_bool(const std::string& k, bool d) const { return has(k) && (*this)[k].type_ == Bool ? (*this)[k].b_ : d; }

 private:
  void check(Type t) const {
    if (type_ != t) throw std::runtime_error("json: wrong type");
  }
  friend struct JsonParser;
  Type type_ = Null;
  bool b_ = false;
  double num_ = 0;
  std::string str_;
  std::vector<Json> arr_;
  std::vector<std::pair<std::string, Json>> obj_;
};

// Escape a string for JSON output (adds quotes).
std::string json_quote(const std::string& s);

}  // namespace lie
