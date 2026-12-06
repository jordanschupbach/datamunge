/** @file base64.c
 *  @brief Encodes bytes as standard base64 for CAD data URIs.
 */
/* Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE. */
#include "base64.h"

#include <datamunge/base/alloc.h>
#include <stdint.h>

/** @brief Standard base64 alphabet in index order. */
static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

datamunge_status datamunge_cad_base64_encode(const unsigned char* data, size_t size, char** out) {
  if (!out || (!data && size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid base64 input or output");

  const size_t groups = size / 3 + (size % 3 != 0);
  if (groups > (SIZE_MAX - 1) / 4)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "base64 output is too large");

  char* text = datamunge_alloc(groups * 4 + 1);
  if (!text) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate base64 output");

  size_t i = 0, j = 0;
  while (size - i >= 3) {
    const uint32_t block = ((uint32_t)data[i] << 16) |
                           ((uint32_t)data[i + 1] << 8) | data[i + 2];
    text[j++] = alphabet[block >> 18];
    text[j++] = alphabet[(block >> 12) & 63];
    text[j++] = alphabet[(block >> 6) & 63];
    text[j++] = alphabet[block & 63];
    i += 3;
  }
  const size_t remaining = size - i;
  if (remaining != 0) {
    const uint32_t block = ((uint32_t)data[i] << 16) |
                           (remaining == 2 ? (uint32_t)data[i + 1] << 8 : 0);
    text[j++] = alphabet[block >> 18];
    text[j++] = alphabet[(block >> 12) & 63];
    text[j++] = remaining == 2 ? alphabet[(block >> 6) & 63] : '=';
    text[j++] = '=';
  }
  text[j] = '\0';
  *out = text;
  return DATAMUNGE_OK;
}
