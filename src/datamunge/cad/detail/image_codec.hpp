// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
#pragma once

/// @file image_codec.hpp
/// @brief C++ adapters for native CAD image dispatch.

#include <cstddef>
#include <string>

/// @brief Image detection, RGBA8 decoding and header inspection.
namespace datamunge::cad::detail::image_codec {

/// @brief Detects PNG, JPEG, BMP or GIF and decodes to row-major RGBA8.
/// @param data Borrowed image bytes.
/// @param len Number of bytes.
/// @param width Receives width on success.
/// @param height Receives height on success.
/// @param out_error Receives the failure message if supplied.
/// @return Pixels to release with std::free, or nullptr on failure.
/// @throws std::length_error If a decoded size overflows.
unsigned char *Decode(const unsigned char *data, size_t len, int *width, int *height, std::string *out_error);

/// @brief Reads a file and decodes its image to RGBA8.
/// @param path NUL-terminated native narrow path.
/// @param width Receives width on success.
/// @param height Receives height on success.
/// @param out_error Receives the failure message if supplied.
/// @return Pixels to release with std::free, or nullptr on failure.
/// @throws std::length_error If a file or decoded size overflows.
unsigned char *DecodeFile(const char *path, int *width, int *height, std::string *out_error);

/// @brief Reads a supported image's header dimensions without decoding pixels.
/// @param data Borrowed image bytes.
/// @param len Number of bytes.
/// @param width Receives width on success if non-null.
/// @param height Receives height on success if non-null.
/// @param out_error Receives the failure message if supplied.
/// @return True on a successful header read.
bool Dimensions(const unsigned char *data, size_t len, int *width, int *height, std::string *out_error);

/// @brief Reads a file and inspects its image dimensions.
/// @param path NUL-terminated native narrow path.
/// @param width Receives width on success if non-null.
/// @param height Receives height on success if non-null.
/// @param out_error Receives the failure message if supplied.
/// @return True on a successful header read.
/// @throws std::length_error If the file size overflows.
bool DimensionsFile(const char *path, int *width, int *height, std::string *out_error);

} // namespace image_codec
