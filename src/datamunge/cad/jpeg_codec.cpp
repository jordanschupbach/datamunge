// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file jpeg_codec.cpp
/// @brief Adapts the C JPEG codec to the CAD pixel and string interfaces.
#include "detail/jpeg_codec.hpp"
#include "detail/jpeg_codec.h"

#include <datamunge/base/bridge.hpp>
#include <cstdlib>

namespace datamunge::cad::detail::jpeg {

unsigned char *Decode(const unsigned char *data, size_t len, int *width, int *height, std::string *out_error) {
  unsigned char* pixels = nullptr;
  const auto status = datamunge_cad_jpeg_decode(data, len, width, height, &pixels, std::malloc);
  if (status != DATAMUNGE_OK && out_error) *out_error = datamunge_last_error();
  return pixels;
}

std::string Encode(int width, int height, int comp, const unsigned char *pixels, int stride_bytes, int quality) {
  char* result = nullptr;
  size_t size = 0;
  const auto status = datamunge_cad_jpeg_encode(width, height, comp, pixels, stride_bytes, quality, &result, &size);
  const base::CBuffer<char> owned(result);
  if (status == DATAMUNGE_INVALID_ARGUMENT || status == DATAMUNGE_LENGTH_ERROR) return {};
  base::check(status);
  return std::string(result, size);
}

} // namespace datamunge::cad::detail::jpeg
