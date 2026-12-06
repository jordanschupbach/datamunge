#pragma once

/// @file farmhash_fingerprint.hpp
/// @brief C++ adapter for the native portable FarmHash fingerprint.

#include <datamunge/nn/detail/farmhash_fingerprint.h>

#include <cstddef>
#include <cstdint>

namespace datamunge::nn::farmhash_detail {

/// @brief Compute the portable FarmHash fingerprint for any input length.
inline std::uint64_t Hash64(const char* bytes, std::size_t length) {
  return datamunge_nn_farmhash_fingerprint64(bytes, length);
}

}  // namespace datamunge::nn::farmhash_detail
