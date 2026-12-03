/** @file game_font_test.c
 *  @brief C tests for the private src/datamunge/game/font.h. */
#include "../../../src/datamunge/game/font.h"

#include <string.h>

#include "../check.h"

int main(void) {
  const unsigned char a[7] = {14, 17, 17, 31, 17, 17, 17};
  const unsigned char question[7] = {14, 17, 1, 2, 4, 0, 4};
  const unsigned char blank[7] = {0};

  CHECK(memcmp(datamunge_game_detail_glyph('A'), a, 7) == 0);
  CHECK(datamunge_game_detail_glyph('a') == datamunge_game_detail_glyph('A')); /* lowercase folds */
  CHECK(memcmp(datamunge_game_detail_glyph(' '), blank, 7) == 0);
  CHECK(memcmp(datamunge_game_detail_glyph('?'), question, 7) == 0);
  CHECK(datamunge_game_detail_glyph('#') == datamunge_game_detail_glyph('?'));  /* unsupported */
  CHECK(datamunge_game_detail_glyph(0xff) == datamunge_game_detail_glyph('?'));
  CHECK(datamunge_game_detail_glyph(0) == datamunge_game_detail_glyph('?'));

  /* Every glyph uses only the five low bits, and every supported non-space glyph is visible. */
  const char* supported = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/-!:.|,?";
  for (const char* p = supported; *p; ++p) {
    const unsigned char* rows = datamunge_game_detail_glyph((unsigned char)*p);
    int bits = 0;
    for (int r = 0; r < DATAMUNGE_GAME_GLYPH_ROWS; ++r) {
      CHECK((rows[r] & ~31u) == 0);
      bits |= rows[r];
    }
    CHECK(bits != 0);
    if (*p != '?') CHECK(rows != datamunge_game_detail_glyph('?'));
  }
  return check_finish();
}
