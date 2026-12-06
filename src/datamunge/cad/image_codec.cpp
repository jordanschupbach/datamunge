// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file image_codec.cpp
/// @brief C++ adapters for CAD image format detection and decoding.
#include "detail/image_codec.hpp"
#include "detail/image_codec.h"

#include <datamunge/base/bridge.hpp>
#include <cstdlib>

namespace datamunge::cad::detail::image_codec {
/// @brief Adapts status codes to the CAD error-string interface.
namespace {

/// @brief Copies an error message if the caller supplied a destination.
bool decoded(datamunge_status status, std::string* error) {
  if (status == DATAMUNGE_LENGTH_ERROR) base::check(status);
  if (status != DATAMUNGE_OK && error) *error = datamunge_last_error();
  return status == DATAMUNGE_OK;
}

} // namespace

unsigned char *Decode(const unsigned char *data, size_t len, int *width, int *height, std::string *out_error) {
  unsigned char* pixels = nullptr;
  decoded(datamunge_cad_image_decode(data, len, width, height, &pixels, std::malloc), out_error);
  return pixels;
}

unsigned char *DecodeFile(const char *path, int *width, int *height, std::string *out_error) {
  unsigned char* pixels = nullptr;
  decoded(datamunge_cad_image_decode_file(path, width, height, &pixels, std::malloc), out_error);
  return pixels;
}

bool Dimensions(const unsigned char *data, size_t len, int *width, int *height, std::string *out_error) {
  return decoded(datamunge_cad_image_dimensions(data, len, width, height), out_error);
}

bool DimensionsFile(const char *path, int *width, int *height, std::string *out_error) {
  return decoded(datamunge_cad_image_dimensions_file(path, width, height), out_error);
}

} // namespace datamunge::cad::detail::image_codec
