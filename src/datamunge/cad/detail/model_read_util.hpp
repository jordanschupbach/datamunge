// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
#pragma once

/// @file model_read_util.hpp
/// @brief C++ byte and path adapters for CAD model importers.

#include "model_read_util.h"

#include <cstdint>
#include <string>
#include <vector>

/// @brief Byte and path helpers for CPU model importers.
namespace datamunge::cad::detail::gfx {

/// @brief Reads a little-endian uint32_t at an already-validated byte offset.
/// @param buf Buffer holding the field.
/// @param offset Starting byte offset.
/// @return Decoded value.
inline uint32_t ReadU32(const std::vector<char>& buf, size_t offset) {
  return datamunge_cad_model_u32(reinterpret_cast<const unsigned char*>(buf.data() + offset));
}

/// @brief Reads a little-endian uint16_t at an already-validated byte offset.
/// @param buf Buffer holding the field.
/// @param offset Starting byte offset.
/// @return Decoded value.
inline uint16_t ReadU16(const std::vector<char>& buf, size_t offset) {
  return datamunge_cad_model_u16(reinterpret_cast<const unsigned char*>(buf.data() + offset));
}

/// @brief Reads a little-endian binary32 at an already-validated byte offset.
/// @param buf Buffer holding the field.
/// @param offset Starting byte offset.
/// @return Decoded value.
inline float ReadF32(const std::vector<char>& buf, size_t offset) {
  return datamunge_cad_model_f32(reinterpret_cast<const unsigned char*>(buf.data() + offset));
}

/// @brief Returns the prefix of a path through its last slash or backslash.
/// @param path Path to split.
/// @return Owned directory prefix, or an empty string if there is no separator.
inline std::string DirOf(const std::string& path) {
  const auto directory = datamunge_cad_model_directory(datamunge_text_n(path.data(), path.size()));
  return std::string(directory.data, directory.size);
}

} // namespace datamunge::cad::detail::gfx
