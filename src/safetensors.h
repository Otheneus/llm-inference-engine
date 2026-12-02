// Read-only memory-mapped safetensors file(s).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace lie {

enum class DType { F32, F16, BF16, I8, U8, I32, I64 };

struct TensorView {
  DType dtype;
  std::vector<int64_t> shape;
  const void* data = nullptr;
  size_t nbytes = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
  }
};

class SafeTensors {
 public:
  // path may be a single .safetensors file or a directory holding
  // model.safetensors or model-0000x-of-0000y.safetensors shards.
  explicit SafeTensors(const std::string& path);
  ~SafeTensors();
  SafeTensors(const SafeTensors&) = delete;
  SafeTensors& operator=(const SafeTensors&) = delete;

  bool has(const std::string& name) const { return tensors_.count(name) != 0; }
  const TensorView& get(const std::string& name) const;
  const std::map<std::string, TensorView>& all() const { return tensors_; }

  // Copy a tensor to fp32 whatever its stored dtype is.
  std::vector<float> to_f32(const std::string& name) const;

 private:
  void map_file(const std::string& file);
  struct Mapping {
    void* addr;
    size_t len;
  };
  std::vector<Mapping> maps_;
  std::map<std::string, TensorView> tensors_;
};

// Scalar conversions (host side).
float bf16_to_f32(uint16_t v);
float f16_to_f32(uint16_t v);
uint16_t f32_to_f16(float f);  // round to nearest even, saturates to inf

}  // namespace lie
