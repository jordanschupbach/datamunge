#pragma once
/// @file font.hpp
/// @brief Original frozen VSim 5x7 bitmap glyphs, without external font assets.
#include <algorithm>
#include <array>

#include "font.h"
namespace datamunge::game::detail {
/// @brief Borrow one uppercase/fallback bitmap for overlay geometry preparation.
/// @param c Input byte; lowercase ASCII is uppercased and unsupported bytes use '?'.
/// @return Immutable seven-row bitmap with five meaningful low bits per row.
inline const std::array<unsigned char, 7>& glyph(unsigned char c) {
  /// @brief Every byte's bitmap, copied once from the C glyph table.
  static const auto table = [] {
    std::array<std::array<unsigned char, 7>, 256> t{};
    for (unsigned i = 0; i < t.size(); ++i) {
      const unsigned char* rows = datamunge_game_detail_glyph(static_cast<unsigned char>(i));
      std::copy(rows, rows + DATAMUNGE_GAME_GLYPH_ROWS, t[i].begin());
    }
    return t;
  }();
  return table[c];
}
} // namespace datamunge::game::detail
