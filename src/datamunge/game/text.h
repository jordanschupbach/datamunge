/** @file text.h
 *  @brief Private: scalar UTF-8 and bounded scene-name validation for the game module.
 *
 *  C++: text.hpp (datamunge::game::detail::utf8, validate_name) wraps this API. Not installed;
 *  include with a path relative to src/datamunge/game/.
 */
#ifndef DATAMUNGE_GAME_TEXT_H
#define DATAMUNGE_GAME_TEXT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Validates scalar UTF-8, rejecting overlong encodings and surrogate code points.
 *  @param text Raw or decoded UTF-8 bytes (need not be NUL-terminated; NUL bytes are ASCII).
 *  @param size Number of bytes.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("invalid UTF-8 in scene string",
 *          "truncated UTF-8 in scene string", "invalid UTF-8 continuation", "invalid UTF-8 scalar"). */
datamunge_status datamunge_game_detail_utf8(const char* text, size_t size);

/** @brief Validates bounded scalar UTF-8 authoring and factory names.
 *  @param name UTF-8 text, at most 128 bytes and without NUL.
 *  @param size Number of bytes.
 *  @param allow_empty Nonzero when the empty string denotes no optional behavior.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("game names require 1..128 UTF-8 bytes
 *          without NUL", or a datamunge_game_detail_utf8() message). */
datamunge_status datamunge_game_detail_validate_name(const char* name, size_t size, int allow_empty);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GAME_TEXT_H */
