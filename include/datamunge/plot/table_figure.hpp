#pragma once
/// @file table_figure.hpp
/// @brief Tables drawn as figures, with column widths measured in the plotting font.

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief Width in pixels of @p text set in the plotting library's embedded font.
/// @param text UTF-8 text.
/// @param font_size Font size in pixels.
/// @return The advance width of the text.
/// @par Example
/// @code
/// std::println("{}", dm::graphics::measure_text("ab", 10) < dm::graphics::measure_text("abc", 10)); // true
/// @endcode
/// @see table_figure()
[[nodiscard]] double measure_text(const std::string& text, double font_size);

/// @brief Options for table_figure().
struct TableFigureOptions {
    std::string title;                     ///< Title (empty for none).
    std::string subtitle;                  ///< Subtitle (empty for none).
    std::vector<char> right_align;         ///< Per column: non-zero right-aligns (numbers); missing entries left-align.
    double font_size{13};                  ///< Cell font size in pixels.
    std::vector<std::size_t> highlight_rows; ///< Body rows (zero-based) drawn on an orange band.
    double max_width{1300};                ///< Width cap in pixels; wider tables shrink the font. The canvas also widens (to this cap) for a long title or subtitle.
};

/// @brief A table drawn as a plot: a shaded header row, banded body rows, left-aligned text and
/// right-aligned number columns, sized to its content.
///
/// The returned plot has its size set from the measured column widths and row count; axes and
/// grid are hidden. It saves like any other plot and can be placed in a layout.
/// @param header Column headings.
/// @param rows Body rows; each must have one cell per heading.
/// @param options Title, alignment, font and highlights.
/// @return The plot.
/// @throws std::invalid_argument For no columns, a ragged row, or a non-positive font size.
/// @par Example
/// @code
/// const auto t = dm::graphics::table_figure({"Rule", "n"}, {{"x ≤ 1", "4"}, {"x > 1", "6"}}, {.right_align = {0, 1}});
/// std::println("{}", t.series().size() > 4); // true
/// @endcode
/// @see measure_text()
[[nodiscard]] RPlot table_figure(const std::vector<std::string>& header, const std::vector<std::vector<std::string>>& rows,
                                 const TableFigureOptions& options = {});

} // namespace datamunge::graphics
