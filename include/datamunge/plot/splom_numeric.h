#ifndef DATAMUNGE_PLOT_SPLOM_NUMERIC_H
#define DATAMUNGE_PLOT_SPLOM_NUMERIC_H

/** @file splom_numeric.h
 *  @brief Quantitative scatter, smooth and contour panels of a pairs plot.
 *  C++: splom.hpp.
 */
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed numeric pairs and optional group or point colors.
 *
 *  Nonfinite pairs and missing group ids are omitted. The axis limits still use
 *  every finite value independently. A per-row palette overrides grouping.
 */
typedef struct datamunge_plot_SplomPairs {
  const double* x;                    /**< Horizontal values, in source row order. */
  const double* y;                    /**< Vertical values in the same order. */
  size_t count;                        /**< Number of rows in both arrays. */
  datamunge_text x_name;              /**< Horizontal variable name for diagnostics. */
  datamunge_text y_name;              /**< Vertical variable name for diagnostics. */
  const int* group;                   /**< Group id per original row, or NULL. Negative means missing. */
  size_t n_groups;                     /**< Number of groups, or zero for ungrouped data. */
  const datamunge_plot_RGB* palette;  /**< Group colors, cycled by group id. */
  size_t n_colors;                     /**< Number of group colors, or zero to use color. */
  const datamunge_plot_RGB* points;   /**< Optional per-row colors, cycled by original row id. */
  size_t n_points;                     /**< Number of per-row colors. */
  datamunge_plot_RGB color;           /**< Ungrouped color for the fit and points. */
  double marker_size;                  /**< Scatter marker size in pixels. */
} datamunge_plot_SplomPairs;

/** @brief Computes the finite variable extent padded by six percent on each side.
 *  @param values Borrowed observations.
 *  @param count Number of observations.
 *  @param range Receives inclusive lower and upper limits, or [0, 1] with no finite values.
 *  @par Example
 *  @code{.c}
 *  const double x[] = {0, 10};
 *  double limits[2];
 *  datamunge_plot_splom_range(x, 2, limits); // -0.6, 10.6
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_plot_splom_range(const double* values, size_t count, double range[2]);

/** @brief Draws prediction bands, scatter points, and local-linear fits in paint order.
 *  @param plot Destination builder.
 *  @param pairs Borrowed data and color options.
 *  @param span Fraction of neighbors, in (0, 1].
 *  @param level Prediction coverage, in (0, 1).
 *  @return DATAMUNGE_OK or a validation, allocation, fit, or builder error.
 *  @par Example
 *  @code{.c}
 *  const double x[] = {0, 1, 2, 3, 4}, y[] = {1, 2, 1, 2, 3};
 *  datamunge_plot_SplomPairs pairs = {0};
 *  pairs.x = x; pairs.y = y; pairs.count = 5; pairs.marker_size = 2.5;
 *  pairs.color = (datamunge_plot_RGB){37,99,235,1};
 *  datamunge_plot_splom_smooth(&builder, &pairs, .75, .95);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_smooth(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_SplomPairs* pairs, double span, double level);

/** @brief Draws product-Gaussian density contours at the pairs plot's four mass levels.
 *  @param plot Destination builder.
 *  @param pairs Borrowed pairs and color options. When every group has insufficient spread, draw points.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const double x[] = {1, 2, 3}, y[] = {1, 3, 2};
 *  datamunge_plot_SplomPairs pairs = {0};
 *  pairs.x = x; pairs.y = y; pairs.count = 3; pairs.marker_size = 2.5;
 *  pairs.color = (datamunge_plot_RGB){37,99,235,1};
 *  datamunge_plot_splom_contours(&builder, &pairs);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_contours(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_SplomPairs* pairs);

DATAMUNGE_C_END
#endif
