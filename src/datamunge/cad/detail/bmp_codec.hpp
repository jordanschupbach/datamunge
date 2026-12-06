// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
#pragma once

/// @file bmp_codec.hpp
/// @brief C++ adapter for the private in-memory BMP decoder.

#include <cstddef>
#include <string>

/// @brief BMP decoding for the CAD image dispatcher.
namespace datamunge::cad::detail::bmp {

/// @brief Decodes 16-, 24-, or 32-bit BI_RGB or BI_BITFIELDS BMP bytes to top-to-bottom RGBA8.
/// @param data Borrowed BMP file contents.
/// @param len Number of available bytes.
/// @param width Receives the width on success.
/// @param height Receives the positive height on success.
/// @param out_error Receives the failure message on error if supplied.
/// @return A buffer owned by the caller, who releases it with std::free, or nullptr on failure.
unsigned char *Decode(const unsigned char *data, size_t len, int *width, int *height, std::string *out_error);

} // namespace datamunge::cad::detail::bmp
