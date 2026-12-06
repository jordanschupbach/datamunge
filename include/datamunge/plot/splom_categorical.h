#ifndef DATAMUNGE_PLOT_SPLOM_CATEGORICAL_H
#define DATAMUNGE_PLOT_SPLOM_CATEGORICAL_H

/** @file splom_categorical.h
 *  @brief Categorical diagonals and mosaic panels for Splom. C++: splom.hpp.
 */
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed categorical column and its displayed levels. */
typedef struct datamunge_plot_SplomCategory {
  const int* codes;              /**< Level id per row, or a negative id when missing. */
  const datamunge_text* levels;  /**< Labels indexed by nonnegative codes. */
  size_t n_levels;                /**< Number of levels. */
  datamunge_text name;            /**< Variable name for the panel heading or diagnostic. */
} datamunge_plot_SplomCategory;

/** @brief Draws a stacked diagonal bar of category counts, with labels when space permits.
 *  @param plot Destination builder with the panel dimensions and margins.
 *  @param column Borrowed category and levels.
 *  @param count Number of source rows.
 *  @param colors Borrowed fill for every level.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const int codes[] = {0, 1, 1};
 *  const datamunge_text names[] = {datamunge_text_of("a"), datamunge_text_of("b")};
 *  const datamunge_plot_SplomCategory column = {codes, names, 2, datamunge_text_of("group")};
 *  const datamunge_plot_RGB colors[] = {{78,121,167,.75}, {242,142,43,.75}};
 *  datamunge_plot_splom_category(&builder, &column, 3, colors);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_category(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_SplomCategory* column, size_t count, const datamunge_plot_RGB* colors);

/** @brief Draws a mosaic shaded by Pearson residuals over complete cases.
 *
 * Absent levels are omitted. The subtitle uses Yates' correction for 2-by-2 tables.
 *  @param plot Destination builder with panel geometry.
 *  @param x Borrowed horizontal category.
 *  @param y Borrowed vertical category.
 *  @param count Number of aligned input rows.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const int a[] = {0, 0, 1, 1}, b[] = {0, 1, 1, 1};
 *  const datamunge_text names[] = {datamunge_text_of("a"), datamunge_text_of("b")};
 *  const datamunge_plot_SplomCategory x = {a, names, 2, datamunge_text_of("x")};
 *  const datamunge_plot_SplomCategory y = {b, names, 2, datamunge_text_of("y")};
 *  datamunge_plot_splom_mosaic(&builder, &x, &y, 4);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_mosaic(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_SplomCategory* x, const datamunge_plot_SplomCategory* y, size_t count);

DATAMUNGE_C_END
#endif
