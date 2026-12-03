#pragma once
/// @file font.hpp
/// @brief Private C++ names for the embedded Computer Modern tables of cmu_serif_font_data.h
///        (datamunge::graphics::detail::cmu_serif), used by the C++ SVG/raster backends
///        (render.cpp). Text layout itself is in detail/text.h; diagrams (diagram.c) use the
///        C tables directly.

#include "../cmu_serif_font_data.h"

#include <cstdint>

namespace datamunge::graphics::detail::cmu_serif {

/// @brief Font units per em.
inline constexpr int units_per_em = DATAMUNGE_PLOT_CMU_SERIF_UNITS_PER_EM;
/// @brief Typographic ascender in font units.
inline constexpr int ascender = DATAMUNGE_PLOT_CMU_SERIF_ASCENDER;
/// @brief Typographic descender in font units.
inline constexpr int descender = DATAMUNGE_PLOT_CMU_SERIF_DESCENDER;

/// @brief Outline commands; MOVE/LINE take 1 point, QUAD 2, CUBIC 3, CLOSE 0.
enum Op : std::uint8_t {
  MOVE = DATAMUNGE_PLOT_CMU_SERIF_MOVE,
  LINE = DATAMUNGE_PLOT_CMU_SERIF_LINE,
  QUAD = DATAMUNGE_PLOT_CMU_SERIF_QUAD,
  CUBIC = DATAMUNGE_PLOT_CMU_SERIF_CUBIC,
  CLOSE = DATAMUNGE_PLOT_CMU_SERIF_CLOSE
};

/// @brief One glyph: code point, advance and slices of ops/points.
using GlyphEntry = datamunge_plot_CmuSerifGlyph;
/// @brief Pair kerning between two glyph-table indices.
using KernPair = datamunge_plot_CmuSerifKern;

/// @brief The glyphs, sorted by code point.
inline constexpr const auto& glyphs = datamunge_plot_cmu_serif_glyphs;
/// @brief Outline commands of every glyph, concatenated.
inline constexpr const auto& ops = datamunge_plot_cmu_serif_ops;
/// @brief Outline points (x, y pairs, font units) of every glyph, concatenated.
inline constexpr const auto& points = datamunge_plot_cmu_serif_points;
/// @brief Kerning pairs, sorted by (left, right).
inline constexpr const auto& kerning = datamunge_plot_cmu_serif_kerning;

} // namespace datamunge::graphics::detail::cmu_serif
