/// @file deflate.cpp
/// @brief C++ string adapters for the native CAD DEFLATE codec.
// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
#include "detail/deflate.hpp"

#include <datamunge/algorithms/checksums.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/image/detail/crc32.h>

#include "detail/deflate.h"

#include <memory>

/// @brief Private CAD checksum and compression adapters.
namespace datamunge::cad::detail::deflate {

uint32_t Crc32(uint32_t crc, const unsigned char* data, size_t len) {
  return datamunge_image_crc32_update(crc, data, len);
}

uint32_t Adler32(uint32_t adler, const unsigned char* data, size_t len) {
  return datamunge_algorithms_adler32_update(adler, data, len);
}

/// @brief C buffer ownership and legacy decode status conversions.
namespace {

/// @brief Owns a library-allocated encoder result while copying it into a string.
std::string encoded(datamunge_status status, const datamunge_cad_DeflateBuffer& result) {
  const std::unique_ptr<unsigned char, decltype(&datamunge_free)> memory(result.data, datamunge_free);
  base::check(status);
  return std::string(reinterpret_cast<const char*>(result.data), result.size);
}

/// @brief Transfers the bytes produced on a successful or malformed decode to the legacy output.
bool decoded(datamunge_status status, const datamunge_cad_DeflateBuffer& result, std::string& out) {
  const std::unique_ptr<unsigned char, decltype(&datamunge_free)> memory(result.data, datamunge_free);
  if (status != DATAMUNGE_OK && status != DATAMUNGE_RUNTIME_ERROR) base::check(status);
  if (result.size) out.assign(reinterpret_cast<const char*>(result.data), result.size);
  else out.clear();
  return status == DATAMUNGE_OK;
}

} // namespace

bool InflateRaw(const unsigned char* data, size_t len, std::string& out, size_t* out_consumed) {
  datamunge_cad_DeflateBuffer buffer{};
  const auto status = datamunge_cad_inflate_raw(data, len, out.max_size(), &buffer, out_consumed);
  return decoded(status, buffer, out);
}

std::string DeflateRaw(const unsigned char* data, size_t len) {
  datamunge_cad_DeflateBuffer buffer{};
  const auto status = datamunge_cad_deflate_raw(data, len, &buffer);
  return encoded(status, buffer);
}

bool InflateZlib(const unsigned char* data, size_t len, std::string& out) {
  datamunge_cad_DeflateBuffer buffer{};
  const auto status = datamunge_cad_inflate_zlib(data, len, out.max_size(), &buffer);
  if (status == DATAMUNGE_INVALID_ARGUMENT) return false;
  return decoded(status, buffer, out);
}

std::string DeflateZlib(const unsigned char* data, size_t len) {
  datamunge_cad_DeflateBuffer buffer{};
  const auto status = datamunge_cad_deflate_zlib(data, len, &buffer);
  return encoded(status, buffer);
}

} // namespace datamunge::cad::detail::deflate
