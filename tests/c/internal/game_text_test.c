/** @file game_text_test.c
 *  @brief C tests for the private src/datamunge/game/text.h. */
#include "../../../src/datamunge/game/text.h"

#include <string.h>

#include "../check.h"

#define UTF8(s) datamunge_game_detail_utf8((s), sizeof(s) - 1)

int main(void) {
  CHECK_OK(UTF8(""));
  CHECK_OK(UTF8("plain ascii"));
  CHECK_OK(UTF8("\xc3\xa9"));         /* U+00E9 */
  CHECK_OK(UTF8("\xe2\x82\xac"));     /* U+20AC */
  CHECK_OK(UTF8("\xf0\x9f\x98\x80")); /* U+1F600 */
  CHECK_OK(UTF8("\xf4\x8f\xbf\xbf")); /* U+10FFFF */
  CHECK_OK(UTF8("a\0b"));             /* NUL is ASCII for raw text */

  CHECK_STATUS(UTF8("\xc0\x80"), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid UTF-8 in scene string");
  CHECK_STATUS(UTF8("\x80"), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid UTF-8 in scene string");
  CHECK_STATUS(UTF8("\xe2\x82"), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "truncated UTF-8 in scene string");
  CHECK_STATUS(UTF8("\xc3("), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid UTF-8 continuation");
  CHECK_STATUS(UTF8("\xe0\x80\x80"), DATAMUNGE_INVALID_ARGUMENT); /* overlong */
  CHECK_STR(datamunge_last_error(), "invalid UTF-8 scalar");
  CHECK_STATUS(UTF8("\xed\xa0\x80"), DATAMUNGE_INVALID_ARGUMENT); /* surrogate */
  CHECK_STR(datamunge_last_error(), "invalid UTF-8 scalar");
  CHECK_STATUS(UTF8("\xf4\x90\x80\x80"), DATAMUNGE_INVALID_ARGUMENT); /* > U+10FFFF */
  CHECK_STR(datamunge_last_error(), "invalid UTF-8 scalar");

  CHECK_OK(datamunge_game_detail_validate_name("player", 6, 0));
  CHECK_OK(datamunge_game_detail_validate_name("", 0, 1));
  CHECK_OK(datamunge_game_detail_validate_name(NULL, 0, 1));
  CHECK_STATUS(datamunge_game_detail_validate_name("", 0, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "game names require 1..128 UTF-8 bytes without NUL");
  CHECK_STATUS(datamunge_game_detail_validate_name("a\0b", 3, 0), DATAMUNGE_INVALID_ARGUMENT);
  {
    char name[129];
    memset(name, 'x', sizeof name);
    CHECK_OK(datamunge_game_detail_validate_name(name, 128, 0));
    CHECK_STATUS(datamunge_game_detail_validate_name(name, 129, 1), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "game names require 1..128 UTF-8 bytes without NUL");
  }
  CHECK_STATUS(datamunge_game_detail_validate_name("\xff", 1, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid UTF-8 in scene string");
  return check_finish();
}
