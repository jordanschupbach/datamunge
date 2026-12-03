/// @file safetensors.cpp
/// @brief Strict bounded Float32 SafeTensors decoder; never executes serialized code.
#include <algorithm>
#include <bit>
#include <datamunge/nn/safetensors.hpp>
#include <fstream>
#include <limits>
#include <map>
#include <set>

// The core's private bounded RFC 8259 reader (duplicate keys rejected, 16 MiB cap), so the decoder
// needs no third-party JSON library.
#include "../game/json.hpp"
namespace datamunge::nn {
NamedTensors load_safetensors(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in)
    throw std::runtime_error("cannot open SafeTensors file");
  auto size = in.tellg();
  if (size < 10 || size > std::streamoff(1073741824))
    throw std::invalid_argument("SafeTensors file size outside bounds");
  in.seekg(0);
  unsigned char bytes[8];
  in.read(reinterpret_cast<char*>(bytes), 8);
  std::uint64_t length = 0;
  for (int i = 0; i < 8; ++i)
    length |= std::uint64_t(bytes[i]) << (8 * i);
  if (length < 2 || length > 16777216 || length > std::uint64_t(size) - 8)
    throw std::invalid_argument("invalid SafeTensors header size");
  std::string header(length, ' ');
  in.read(header.data(), length);
  using datamunge::game::detail::Json;
  Json meta;
  try {
    meta = datamunge::game::detail::JsonParser(header).parse();
  } catch (const std::exception& error) {
    if (std::string_view(error.what()).find("duplicate") != std::string_view::npos)
      throw std::invalid_argument("duplicate SafeTensors JSON key");
    throw std::invalid_argument("invalid SafeTensors JSON");
  }
  if (meta.kind != Json::Kind::Object)
    throw std::invalid_argument("SafeTensors header must be an object");
  // An exact nonnegative integer token (no sign, fraction or exponent).
  auto natural = [](const Json& value, const char* message) {
    if (value.kind != Json::Kind::Number)
      throw std::invalid_argument(message);
    try {
      return value.integer();
    } catch (const std::exception&) {
      throw std::invalid_argument(message);
    }
  };
  NamedTensors                                         out;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
  const std::uint64_t                                  payload = std::uint64_t(size) - 8 - length;
  for (const auto& [name, entry] : meta.object) {
    if (name == "__metadata__")
      continue;
    const Json* dtype   = entry.kind == Json::Kind::Object ? entry.find("dtype") : nullptr;
    const Json* shapes  = entry.kind == Json::Kind::Object ? entry.find("shape") : nullptr;
    const Json* offsets = entry.kind == Json::Kind::Object ? entry.find("data_offsets") : nullptr;
    if (!dtype || dtype->kind != Json::Kind::String || dtype->text != "F32" || !shapes ||
        shapes->kind != Json::Kind::Array || !offsets || offsets->kind != Json::Kind::Array ||
        offsets->array.size() != 2)
      throw std::invalid_argument("unsupported SafeTensors entry");
    Shape         shape;
    std::uint64_t count = 1;
    for (const auto& d : shapes->array) {
      auto n = natural(d, "invalid SafeTensors shape");
      if (n && count > payload / 4 / n)
        throw std::invalid_argument("SafeTensors element count overflow");
      count *= n;
      shape.push_back(n);
    }
    auto begin = natural(offsets->array[0], "invalid SafeTensors offset");
    auto end   = natural(offsets->array[1], "invalid SafeTensors offset");
    if (begin > end || end > payload || end - begin != count * 4)
      throw std::invalid_argument("SafeTensors data range mismatch");
    ranges.emplace_back(begin, end);
    std::vector<float> values(count);
    in.seekg(8 + length + begin);
    in.read(reinterpret_cast<char*>(values.data()), count * 4);
    if (!in)
      throw std::runtime_error("truncated SafeTensors data");
    if constexpr (std::endian::native != std::endian::little)
      for (auto& v : values)
        v = std::bit_cast<float>(std::byteswap(std::bit_cast<std::uint32_t>(v)));
    out.emplace_back(name, from_vector(values, shape));
  }
  std::sort(ranges.begin(), ranges.end());
  std::uint64_t end = 0;
  for (auto range : ranges) {
    if (range.first != end)
      throw std::invalid_argument("SafeTensors gaps or overlapping entries");
    end = range.second;
  }
  if (end != payload)
    throw std::invalid_argument("SafeTensors trailing payload");
  return out;
}
} // namespace datamunge::nn
