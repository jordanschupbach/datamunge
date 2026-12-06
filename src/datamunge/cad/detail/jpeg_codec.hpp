// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
#pragma once

/// @file jpeg_codec.hpp
/// @brief C++ adapters for the CAD in-memory JPEG codec.

#include <cstddef>
#include <string>

/// @brief In-memory JPEG operations for CAD.
namespace datamunge::cad::detail::jpeg {

/// @brief Decodes 8-bit sequential or progressive Huffman JPEG to opaque RGBA8.
/// @param data Borrowed JPEG bytes.
/// @param len Byte count.
/// @param width Receives the width on success.
/// @param height Receives the height on success.
/// @param out_error Receives the error message when decoding fails, if supplied.
/// @return Caller-owned RGBA8 pixels, released with std::free, or nullptr on failure.
unsigned char *Decode(const unsigned char *data, size_t len, int *width, int *height, std::string *out_error);

/// @brief Encodes an 8-bit baseline JFIF frame.
/// @param width Width in pixels.
/// @param height Height in pixels.
/// @param comp Channel count (1 gray, 3 RGB, or 4 RGBA with alpha dropped).
/// @param pixels Borrowed row-major pixel bytes.
/// @param stride_bytes Nonnegative byte distance between rows.
/// @param quality Quantization quality, clamped to [1, 100].
/// @return Encoded JFIF bytes, or an empty string for invalid or excessive dimensions.
/// @throws std::bad_alloc If the encoded stream cannot be allocated.
std::string Encode(int width, int height, int comp, const unsigned char *pixels, int stride_bytes, int quality);

} // namespace datamunge::cad::detail::jpeg
