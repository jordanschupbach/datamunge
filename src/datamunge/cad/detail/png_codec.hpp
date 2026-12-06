// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
#pragma once

/// @file png_codec.hpp
/// @brief C++ adapters for the private in-memory PNG codec.

#include <cstddef>
#include <string>

/// @brief PNG and APNG scanline operations for CAD.
namespace datamunge::cad::detail::png {

/// @brief Decodes non-interlaced PNG to tightly packed, row-major RGBA8.
/// @param data PNG bytes.
/// @param len Number of bytes.
/// @param width Receives the image width on success.
/// @param height Receives the image height on success.
/// @param out_error Receives the failure message on error if supplied.
/// @return A buffer owned by the caller, who releases it with std::free, or nullptr on failure.
/// @throws std::length_error If the decoded data size overflows.
unsigned char *Decode(const unsigned char *data, size_t len, int *width, int *height, std::string *out_error);

/// @brief Encodes an 8-bit PNG with adaptive scanline filters.
/// @param width Image width in pixels.
/// @param height Image height in pixels.
/// @param comp Channels per pixel (1 gray, 2 gray-alpha, 3 RGB, or 4 RGBA).
/// @param pixels Row-major input bytes.
/// @param stride_bytes Nonnegative distance in bytes between row starts.
/// @return Complete PNG bytes, or an empty string for invalid input.
/// @throws std::length_error If the image exceeds the supported byte count.
/// @throws std::bad_alloc If the encoded result cannot be allocated.
std::string Encode(int width, int height, int comp, const unsigned char *pixels, int stride_bytes);

/// @brief Encodes the zlib-compressed scanlines shared by PNG and APNG.
/// @param width Image width in pixels.
/// @param height Image height in pixels.
/// @param comp Channels per pixel (1 gray, 2 gray-alpha, 3 RGB, or 4 RGBA).
/// @param pixels Row-major input bytes.
/// @param stride_bytes Nonnegative distance in bytes between row starts.
/// @return Compressed scanlines, or an empty string for invalid input.
/// @throws std::length_error If the image exceeds the supported byte count.
/// @throws std::bad_alloc If the encoded result cannot be allocated.
std::string EncodeImageData(int width, int height, int comp, const unsigned char *pixels, int stride_bytes);

} // namespace datamunge::cad::detail::png
