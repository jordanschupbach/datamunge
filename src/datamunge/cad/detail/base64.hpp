// Ported from mep; MIT license: third_party_licenses/mep-cad-LICENSE.
#pragma once

/// @file base64.hpp
/// @brief C++ adapter for the private CAD base64 encoder.

#include "base64.h"

#include <datamunge/base/bridge.hpp>
#include <string>

/// @brief glTF data URI encoding.
namespace datamunge::cad::detail::base64 {

/**
 * @brief Encodes raw bytes as standard base64 with '=' padding.
 * @param data The bytes to encode.
 * @param len How many bytes to read from `data`.
 * @return The base64 text, unwrapped (no line breaks), as the `data:`
 *         URI and JSON payload forms both want it.
 */
inline std::string Encode(const unsigned char *data, size_t len) {
  char* encoded = nullptr;
  base::check(datamunge_cad_base64_encode(data, len, &encoded));
  return base::take_string(encoded);
}

}  // namespace base64
