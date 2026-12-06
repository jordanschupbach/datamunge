// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file png_codec.cpp
/// @brief Adapts the native PNG codec to the existing CAD string and pixel interfaces.
#include "detail/png_codec.hpp"
#include "detail/png_codec.h"

#include <datamunge/base/bridge.hpp>
#include <cstdlib>

namespace datamunge::cad::detail::png {
/// @brief Conversion from library-owned buffers to C++ byte strings.
namespace {

/// @brief Copies a native encoded result into a C++ byte string and releases its storage.
std::string encoded(datamunge_status status, const datamunge_cad_PngBuffer& result) {
  const base::CBuffer<unsigned char> owned(result.data);
  if (status == DATAMUNGE_INVALID_ARGUMENT) return {};
  base::check(status);
  return std::string(reinterpret_cast<const char*>(result.data), result.size);
}

} // namespace

unsigned char *Decode(const unsigned char *data, size_t len, int *width, int *height, std::string *out_error) {
  unsigned char* pixels = nullptr;
  const auto status = datamunge_cad_png_decode(data, len, width, height, &pixels, std::malloc);
  if (status == DATAMUNGE_LENGTH_ERROR) base::check(status);
  if (status != DATAMUNGE_OK && out_error) *out_error = datamunge_last_error();
  return pixels;
}

std::string Encode(int width, int height, int comp, const unsigned char *pixels, int stride_bytes) {
  datamunge_cad_PngBuffer result{};
  const auto status = datamunge_cad_png_encode(width, height, comp, pixels, stride_bytes, &result);
  return encoded(status, result);
}

std::string EncodeImageData(int width, int height, int comp, const unsigned char *pixels, int stride_bytes) {
  datamunge_cad_PngBuffer result{};
  const auto status = datamunge_cad_png_encode_data(width, height, comp, pixels, stride_bytes, &result);
  return encoded(status, result);
}

} // namespace datamunge::cad::detail::png
