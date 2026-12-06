// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
#pragma once

/// @file gif_codec.hpp
/// @brief C++ adapter for the private in-memory GIF decoder.

#include <cstddef>
#include <string>

/// @brief GIF decoding for the CAD image dispatcher.
namespace datamunge::cad::detail::gif {

/// @brief Composites the first GIF image onto its logical screen as RGBA8.
/// @param data Borrowed GIF file contents.
/// @param len Number of available bytes.
/// @param width Receives the logical screen width on success.
/// @param height Receives the logical screen height on success.
/// @param out_error Receives the failure message on error if supplied.
/// @return A buffer owned by the caller, who releases it with std::free, or nullptr on failure.
unsigned char *Decode(const unsigned char *data, size_t len, int *width, int *height, std::string *out_error);

} // namespace datamunge::cad::detail::gif
