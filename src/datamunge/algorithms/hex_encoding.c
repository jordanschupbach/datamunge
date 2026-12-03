/** @file hex_encoding.c
 *  @brief Lowercase hexadecimal encoding (datamunge/algorithms/hex_encoding.h). */
#include <datamunge/algorithms/hex_encoding.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>

size_t datamunge_algorithms_to_hex_max_bytes(void) { return ((size_t)PTRDIFF_MAX - 1) / 2 / 2; }

void datamunge_algorithms_to_hex_into(datamunge_text bytes, char* out) {
  static const char digits[] = "0123456789abcdef";
  size_t i;
  for (i = 0; i < bytes.size; ++i) {
    unsigned char byte = (unsigned char)bytes.data[i];
    out[2 * i] = digits[byte >> 4];
    out[2 * i + 1] = digits[byte & 15];
  }
}

datamunge_status datamunge_algorithms_to_hex(datamunge_text bytes, char** out) {
  char* s;
  if (bytes.size > datamunge_algorithms_to_hex_max_bytes())
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "to_hex: encoded size exceeds string capacity");
  s = (char*)datamunge_alloc(bytes.size * 2 + 1);
  if (!s) return datamunge_error(DATAMUNGE_NO_MEMORY, "to_hex: out of memory");
  datamunge_algorithms_to_hex_into(bytes, s);
  s[bytes.size * 2] = '\0';
  *out = s;
  return DATAMUNGE_OK;
}
