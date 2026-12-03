#pragma once
/// @file text.hpp
/// @brief Private scalar UTF-8 and bounded native scene-name validation.
#include <datamunge/base/bridge.hpp>

#include <stdexcept>
#include <string_view>

#include "text.h"
/// @brief Private text and scene serialization helpers.
namespace datamunge::game::detail {
/// @brief Validate scalar UTF-8, rejecting overlong encodings and surrogate code points.
/// @param text Raw or decoded UTF-8 bytes.
inline void utf8(std::string_view text) { base::check(datamunge_game_detail_utf8(text.data(), text.size())); }

/// @brief Validate bounded scalar UTF-8 authoring and factory names.
/// @param name UTF-8 text, at most 128 bytes and without NUL.
/// @param allow_empty Whether the empty string denotes no optional behavior.
inline void validate_name(std::string_view name, bool allow_empty = false) {
  base::check(datamunge_game_detail_validate_name(name.data(), name.size(), allow_empty ? 1 : 0));
}
} // namespace datamunge::game::detail
