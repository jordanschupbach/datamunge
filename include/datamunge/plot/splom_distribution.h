#ifndef DATAMUNGE_PLOT_SPLOM_DISTRIBUTION_H
#define DATAMUNGE_PLOT_SPLOM_DISTRIBUTION_H

/** @file splom_distribution.h
 *  @brief Numeric diagonals and mixed-variable rainclouds for Splom. C++: splom.hpp.
 */
#include <datamunge/plot/splom_categorical.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed observations and optional grouping for a numeric diagonal. */
typedef struct datamunge_plot_SplomDistribution {
  const double* values;                 /**< Observations in source order. */
  size_t count;                         /**< Number of observations and optional group IDs. */
  datamunge_text name;                   /**< Variable name for headings and diagnostics. */
  const int* groups;                    /**< Optional group IDs, with negative IDs representing missing. */
  size_t n_groups;                       /**< Number of groups, or zero for an ungrouped density. */
  const datamunge_plot_RGB* colors;      /**< Density group palette, cycled in group order. */
  size_t n_colors;                       /**< Number of colors, or zero to use color for all groups. */
  datamunge_plot_RGB color;              /**< Default density color and histogram fill. */
} datamunge_plot_SplomDistribution;

/** @brief Draws the numeric diagonal in a pairs plot.
 *  @param plot Empty panel builder with the desired dimensions and axes.
 *  @param column Aligned borrowed values and optional groups.
 *  @param density Draw one Gaussian curve per group when possible. Otherwise draw a histogram
 *                 of all finite values, including rows with missing group IDs.
 *  @param bins Positive number of bins when a histogram is drawn.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const double x[] = {1, 2, 5};
 *  const datamunge_plot_SplomDistribution column = {
 *    x, 3, datamunge_text_of("x"), NULL, 0, NULL, 0, {78,121,167,1}};
 *  datamunge_plot_splom_distribution(&builder, &column, true, 8);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_distribution(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_SplomDistribution* column, bool density, size_t bins);

/** @brief Draws a half violin, box, and reproducibly jittered points for each category.
 *  @param plot Destination pane builder.
 *  @param category Category IDs and tick labels aligned with @p numeric.
 *  @param numeric Numeric observations. Its optional grouping and colors are ignored.
 *  @param colors Base color per category. The cloud and points scale each color's opacity.
 *  @param vertical If true place categories on the horizontal axis.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const int ids[] = {0, 1, 1};
 *  const double x[] = {1, 2, 5};
 *  const datamunge_text labels[] = {datamunge_text_of("a"), datamunge_text_of("b")};
 *  const datamunge_plot_SplomCategory category = {ids, labels, 2, datamunge_text_of("group")};
 *  const datamunge_plot_SplomDistribution numeric = {
 *    x, 3, datamunge_text_of("x"), NULL, 0, NULL, 0, {78,121,167,1}};
 *  const datamunge_plot_RGB colors[] = {{78,121,167,.75}, {242,142,43,.75}};
 *  datamunge_plot_splom_raincloud(&builder, &category, &numeric, colors, true);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_raincloud(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_SplomCategory* category, const datamunge_plot_SplomDistribution* numeric,
    const datamunge_plot_RGB* colors, bool vertical);

DATAMUNGE_C_END
#endif
