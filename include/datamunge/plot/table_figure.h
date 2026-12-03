/** @file table_figure.h
 *  @brief Text widths in the plotting font, and tables drawn as plots (a shaded header row,
 *         banded body rows, left- or right-aligned cells, sized to their content).
 *
 *  C++: datamunge/plot/table_figure.hpp (`graphics::measure_text()`, `graphics::table_figure()`).
 */
#ifndef DATAMUNGE_PLOT_TABLE_FIGURE_H
#define DATAMUNGE_PLOT_TABLE_FIGURE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Width in pixels of @p text set in the embedded plotting font (CMU Serif, with pair
 *         kerning) at @p font_size pixels per em. Malformed UTF-8 counts as U+FFFD; characters
 *         the font lacks are measured as '?'. */
DATAMUNGE_C_API double datamunge_plot_measure_text(datamunge_text text, double font_size);

/** @brief Options of datamunge_plot_table_figure() (C++ `TableFigureOptions`); arrays are borrowed. */
typedef struct datamunge_plot_TableFigureOptions {
  datamunge_text title;          /**< Title (empty for none). */
  datamunge_text subtitle;       /**< Subtitle (empty for none). */
  const char* right_align;       /**< Per column: non-zero right-aligns; missing entries left-align. */
  size_t n_right_align;          /**< Number of right_align entries. */
  double font_size;              /**< Cell font size in pixels. */
  const size_t* highlight_rows;  /**< Body rows (zero-based) drawn on an orange band. */
  size_t n_highlight_rows;       /**< Number of highlighted rows. */
  double max_width;              /**< Width cap in pixels; wider tables shrink the font. */
} datamunge_plot_TableFigureOptions;

/** @brief Defaults: no title or subtitle, left-aligned, 13 px, no highlights, 1300 px cap. */
DATAMUNGE_C_API datamunge_plot_TableFigureOptions datamunge_plot_TableFigureOptions_default(void);

/** @brief Draws a table onto @p p (normally an empty plot), sets its size from the measured
 *         column widths and row count, and hides axes and grid (table_figure()).
 *  @param header Column headings.
 *  @param cols Number of headings.
 *  @param cells Body cells, row-major: row i holds the next row_sizes[i] cells.
 *  @param row_sizes Cells in each body row.
 *  @param rows Number of body rows.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("table_figure: need at least one column", "table_figure:
 *          font size must be positive", "table_figure: every row needs one cell per column",
 *          verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_table_figure(datamunge_plot_PlotBuilder* p, const datamunge_text* header,
                                                            size_t cols, const datamunge_text* cells,
                                                            const size_t* row_sizes, size_t rows,
                                                            const datamunge_plot_TableFigureOptions* options);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_TABLE_FIGURE_H */
