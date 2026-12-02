#include "safetensors.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "json.h"

namespace lie {

float bf16_to_f32(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

float f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t man = h & 0x3FF;
  uint32_t u;
  if (exp == 0) {
    if (man == 0) {
      u = sign;
    } else {  // subnormal
      exp = 127 - 15 + 1;
      while (!(man & 0x400)) { man <<= 1; --exp; }
      man &= 0x3FF;
      u = sign | (exp << 23) | (man << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000 | (man << 13);
  } else {
    u = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  float f;
  memcpy(&f, &u, 4);
  return f;
}

uint16_t f32_to_f16(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000;
  int32_t exp = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
  uint32_t man = x & 0x7FFFFF;
  if (((x >> 23) & 0xFF) == 0xFF) return (uint16_t)(sign | 0x7C00 | (man ? 0x200 : 0));
  if (exp >= 31) return (uint16_t)(sign | 0x7C00);
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    man |= 0x800000;
    int shift = 14 - exp;
    uint32_t h = man >> shift;
    uint32_t rem = man & ((1u << shift) - 1);
    uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) ++h;
    return (uint16_t)(sign | h);
  }
  uint32_t h = sign | ((uint32_t)exp << 10) | (man >> 13);
  uint32_t rem = man & 0x1FFF;
  if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) ++h;  // may carry into exp: fine
  return (uint16_t)h;
}

static DType parse_dtype(const std::string& s) {
  if (s == "F32") return DType::F32;
  if (s == "F16") return DType::F16;
  if (s == "BF16") return DType::BF16;
  if (s == "I8") return DType::I8;
  if (s == "U8") return DType::U8;
  if (s == "I32") return DType::I32;
  if (s == "I64") return DType::I64;
  throw std::runtime_error("safetensors: unsupported dtype " + s);
}

SafeTensors::SafeTensors(const std::string& path) {
  struct stat st;
  if (stat(path.c_str(), &st) != 0) throw std::runtime_error("cannot stat " + path);
  if (S_ISDIR(st.st_mode)) {
    std::vector<std::string> files;
    DIR* d = opendir(path.c_str());
    while (dirent* e = readdir(d)) {
      std::string n = e->d_name;
      if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") files.push_back(path + "/" + n);
    }
    closedir(d);
    std::sort(files.begin(), files.end());
    if (files.empty()) throw std::runtime_error("no .safetensors in " + path);
    for (auto& f : files) map_file(f);
  } else {
    map_file(path);
  }
}

SafeTensors::~SafeTensors() {
  for (auto& m : maps_) munmap(m.addr, m.len);
}

void SafeTensors::map_file(const std::string& file) {
  int fd = open(file.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + file);
  struct stat st;
  fstat(fd, &st);
  size_t len = (size_t)st.st_size;
  void* addr = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (addr == MAP_FAILED) throw std::runtime_error("mmap failed " + file);
  maps_.push_back({addr, len});

  const uint8_t* base = (const uint8_t*)addr;
  uint64_t hlen;
  memcpy(&hlen, base, 8);
  if (hlen + 8 > len) throw std::runtime_error("bad safetensors header " + file);
  Json h = Json::parse(std::string((const char*)base + 8, hlen));
  const uint8_t* data = base + 8 + hlen;
  for (auto& kv : h.obj()) {
    if (kv.first == "__metadata__") continue;
    const Json& t = kv.second;
    TensorView v;
    v.dtype = parse_dtype(t["dtype"].str());
    for (auto& d : t["shape"].arr()) v.shape.push_back(d.i64());
    size_t b = (size_t)t["data_offsets"][0].i64();
    size_t e = (size_t)t["data_offsets"][1].i64();
    if (8 + hlen + e > len) throw std::runtime_error("tensor out of file: " + kv.first);
    v.data = data + b;
    v.nbytes = e - b;
    tensors_[kv.first] = v;
  }
}

const TensorView& SafeTensors::get(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("missing tensor " + name);
  return it->second;
}

std::vector<float> SafeTensors::to_f32(const std::string& name) const {
  const TensorView& t = get(name);
  std::vector<float> out((size_t)t.numel());
  const size_t n = out.size();
  switch (t.dtype) {
    case DType::F32:
      memcpy(out.data(), t.data, n * 4);
      break;
    case DType::BF16: {
      const uint16_t* s = (const uint16_t*)t.data;
#pragma omp parallel for
      for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(s[i]);
      break;
    }
    case DType::F16: {
      const uint16_t* s = (const uint16_t*)t.data;
#pragma omp parallel for
      for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(s[i]);
      break;
    }
    default:
      throw std::runtime_error("to_f32: unsupported dtype for " + name);
  }
  return out;
}

}  // namespace lie
