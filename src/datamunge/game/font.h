/** @file font.h
 *  @brief Private: original frozen VSim 5x7 bitmap glyphs, without external font assets.
 *
 *  C++: font.hpp (datamunge::game::detail::glyph) wraps this API. Not installed; include with a
 *  path relative to src/datamunge/game/.
 */
#ifndef DATAMUNGE_GAME_FONT_H
#define DATAMUNGE_GAME_FONT_H

#include <datamunge/base/export.h>

DATAMUNGE_C_BEGIN

/** @brief Number of bitmap rows in one glyph. */
#define DATAMUNGE_GAME_GLYPH_ROWS 7

/** @brief Borrows one uppercase/fallback bitmap for overlay geometry preparation.
 *  @param c Input byte; lowercase ASCII is uppercased and unsupported bytes use '?'. Space is blank.
 *  @return Immutable static array of DATAMUNGE_GAME_GLYPH_ROWS rows, five meaningful low bits per
 *          row (bit 4 is the leftmost column). Never NULL. */
const unsigned char* datamunge_game_detail_glyph(unsigned char c);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GAME_FONT_H */
