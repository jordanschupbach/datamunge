// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file gif_codec.cpp
/// @brief Adapts the native GIF decoder to the CAD image dispatcher.
#include "detail/gif_codec.hpp"
#include "detail/gif_codec.h"

#include <cstdlib>

namespace datamunge::cad::detail::gif {

unsigned char *Decode(const unsigned char *data, size_t len, int *width, int *height, std::string *out_error) {
  unsigned char* pixels = nullptr;
  const auto status = datamunge_cad_gif_decode(data, len, width, height, &pixels, std::malloc);
  if (status != DATAMUNGE_OK && out_error) *out_error = datamunge_last_error();
  return pixels;
}

} // namespace datamunge::cad::detail::gif
