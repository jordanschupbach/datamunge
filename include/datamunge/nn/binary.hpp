// Bounded binary file reads and checked dimension arithmetic for data loaders
// (port of tflow's common/data/binary.h).
#pragma once

/// @file binary.hpp
/// @brief Bounded binary file access and checked loader arithmetic.

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/binary.h>

/// @brief Validated host-side formats and fitted preprocessing for neural-network inputs.
namespace datamunge::nn::data {

/// @brief Owned sequence of eight-bit bytes.
using Bytes = std::vector<std::uint8_t>;

/// @brief Read an entire binary file subject to a byte limit.
///
/// The size is checked before allocation. This is not a concurrent-writer snapshot guarantee.
/// @param path Input file; no expansion of shell variables.
/// @param max_bytes Maximum file length, default 512 MiB.
/// @return Owned bytes, including an empty vector for an empty file.
/// @throws std::runtime_error On open/read errors, a growing file or an exceeded limit.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto bytes = d::ReadBinary("weights.npz");
/// @endcode
/// @see WriteBinary()
inline Bytes ReadBinary(
    const std::filesystem::path& path,
    std::size_t                  max_bytes = 512ull * 1024 * 1024) {
  Bytes result;
  const auto destination = [](void* userdata, std::size_t size, std::uint8_t** out) noexcept {
    return base::guard([&] {
      auto& bytes = *static_cast<Bytes*>(userdata);
      bytes.resize(size);
      *out = bytes.data();
    });
  };
  const auto status = datamunge_nn_binary_read_into(path.c_str(), max_bytes, destination, &result);
  if (status == DATAMUNGE_IO_ERROR)
    throw std::runtime_error(std::string(datamunge_last_error()) + " " + path.string());
  base::check(status);
  return result;
}

/// @brief Replace a binary file with exactly the supplied bytes.
/// @param path Output file; its parent must exist.
/// @param bytes Owned input bytes; unchanged.
/// @throws std::runtime_error On open, write or close failure.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// d::WriteBinary("empty.bin", {});
/// @endcode
/// @see ReadBinary()
inline void WriteBinary(const std::filesystem::path& path, const Bytes& bytes) {
  const auto status = datamunge_nn_binary_write(path.c_str(), bytes.data(), bytes.size());
  if (status == DATAMUNGE_IO_ERROR)
    throw std::runtime_error(std::string(datamunge_last_error()) + " " + path.string());
  base::check(status);
}

/// @brief Multiply loader dimensions with overflow detection.
/// @param a First unsigned dimension.
/// @param b Second unsigned dimension.
/// @return Exact product; zero if either factor is zero.
/// @throws std::invalid_argument If the product exceeds size_t.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto pixels = d::Product(32, 32); // 1024
/// @endcode
/// @see BigEndian32()
inline std::size_t Product(std::size_t a, std::size_t b) {
  std::size_t result = 0;
  base::check(datamunge_nn_binary_product(a, b, &result));
  return result;
}

/// @brief Decode a four-byte big-endian unsigned integer.
/// @param bytes Input storage, unchanged.
/// @param offset Zero-based position of its first byte.
/// @return Decoded 32-bit value.
/// @throws std::invalid_argument If fewer than four bytes remain.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto rank = d::BigEndian32({0,0,8,3}, 0); // 2051
/// @endcode
/// @see Product()
inline std::uint32_t BigEndian32(const Bytes& bytes, std::size_t offset) {
  std::uint32_t result = 0;
  base::check(datamunge_nn_binary_big_endian32(bytes.data(), bytes.size(), offset, &result));
  return result;
}

} // namespace datamunge::nn::data
