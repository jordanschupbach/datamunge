/** @file text.c
 *  @brief Private scalar UTF-8 and bounded scene-name validation. */
#include "text.h"

#include <string.h>

datamunge_status datamunge_game_detail_utf8(const char* text, size_t size) {
  for (size_t i = 0; i < size;) {
    const unsigned char first = (unsigned char)text[i++];
    if (first < 128) continue;
    unsigned code;
    size_t count;
    if (first >= 0xc2 && first <= 0xdf) {
      code = first & 31;
      count = 1;
    } else if (first >= 0xe0 && first <= 0xef) {
      code = first & 15;
      count = 2;
    } else if (first >= 0xf0 && first <= 0xf4) {
      code = first & 7;
      count = 3;
    } else
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid UTF-8 in scene string");
    if (count > size - i) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "truncated UTF-8 in scene string");
    for (size_t j = 0; j < count; ++j) {
      const unsigned char c = (unsigned char)text[i++];
      if ((c & 0xc0) != 0x80) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid UTF-8 continuation");
      code = (code << 6) | (c & 63);
    }
    if ((count == 1 && code < 128) || (count == 2 && code < 2048) || (count == 3 && code < 65536) || code > 0x10ffff ||
        (code >= 0xd800 && code <= 0xdfff))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid UTF-8 scalar");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_game_detail_validate_name(const char* name, size_t size, int allow_empty) {
  if ((size == 0 && !allow_empty) || size > 128 || (size && memchr(name, '\0', size) != NULL))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "game names require 1..128 UTF-8 bytes without NUL");
  return datamunge_game_detail_utf8(name, size);
}
