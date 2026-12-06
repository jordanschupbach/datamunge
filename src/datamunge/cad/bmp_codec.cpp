// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file bmp_codec.cpp
/// @brief Adapts the native BMP decoder to the existing CAD image dispatcher.
#include "detail/bmp_codec.hpp"
#include "detail/bmp_codec.h"

#include <cstdlib>

namespace datamunge::cad::detail::bmp {

unsigned char *Decode(const unsigned char *data, size_t len, int *width, int *height, std::string *out_error) {
  unsigned char* pixels = nullptr;
  const auto status = datamunge_cad_bmp_decode(data, len, width, height, &pixels, std::malloc);
  if (status != DATAMUNGE_OK && out_error) *out_error = datamunge_last_error();
  return pixels;
}

} // namespace datamunge::cad::detail::bmp
