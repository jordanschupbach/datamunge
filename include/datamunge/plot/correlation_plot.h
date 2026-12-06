#ifndef DATAMUNGE_PLOT_CORRELATION_PLOT_H
#define DATAMUNGE_PLOT_CORRELATION_PLOT_H

/** @file correlation_plot.h
 *  @brief Correlation glyphs and optional average-linkage ordering.
 *  C++: graph_charts.hpp.
 */
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Shape drawn for each coefficient. */
typedef enum datamunge_plot_CorrelationGlyph {
  DATAMUNGE_PLOT_CORRELATION_SQUARE,  /**< Square with area proportional to absolute correlation. */
  DATAMUNGE_PLOT_CORRELATION_CIRCLE,  /**< Circle with area proportional to absolute correlation. */
  DATAMUNGE_PLOT_CORRELATION_ELLIPSE, /**< Ellipse with tilt and eccentricity set by correlation. */
  DATAMUNGE_PLOT_CORRELATION_NUMBER   /**< Coefficient text on a colored tile. */
} datamunge_plot_CorrelationGlyph;

/** @brief Appearance and significance marks for a correlation matrix. */
typedef struct datamunge_plot_CorrelationPlotOptions {
  datamunge_plot_CorrelationGlyph glyph; /**< Shape drawn for each coefficient. */
  bool cluster;                           /**< Order by average-linkage clustering on 1 - r. */
  const datamunge_cvec_f64* p_values;      /**< Borrowed rows of p-values, or NULL. */
  size_t n_p_rows;                        /**< Number of p-value rows, or zero. */
  double alpha;                           /**< Crosses mark p-values above this level. */
  bool lower_only;                        /**< Omit cells above the diagonal. */
  bool color_bar;                         /**< Include the legend for r. */
} datamunge_plot_CorrelationPlotOptions;

/** @brief Returns variable ids in display order, using average linkage on 1 - r when requested.
 *  @param correlations Borrowed square matrix rows, used only if clustering three or more variables.
 *  @param count Number of variables.
 *  @param cluster Whether to reorder the variables.
 *  @param out Receives count variable ids.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  size_t order[3];
 *  datamunge_plot_correlation_order(NULL, 3, false, order); // 0, 1, 2
 *  @endcode
 *  @see datamunge_plot_average_linkage()
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_correlation_order(const datamunge_cvec_f64* correlations,
    size_t count, bool cluster, size_t* out);

/** @brief Draws correlations on a diverging scale with optional significance crosses.
 *  @param plot Destination builder, typically a fresh plot.
 *  @param correlations Borrowed square correlation matrix rows.
 *  @param count Number of matrix rows.
 *  @param labels Borrowed name for each variable.
 *  @param n_labels Number of names. Must equal count and be positive.
 *  @param options Settings, or NULL for circles in input order with a color bar.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or a builder error.
 *  @par Example
 *  @code{.c}
 *  const double r[] = {1, .5, .5, 1};
 *  const datamunge_cvec_f64 rows[] = {{r, 2, 1}, {r + 2, 2, 1}};
 *  const datamunge_text labels[] = {datamunge_text_of("a"), datamunge_text_of("b")};
 *  datamunge_plot_correlation_plot(&builder, rows, 2, labels, 2, NULL);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_correlation_plot(datamunge_plot_PlotBuilder* plot,
    const datamunge_cvec_f64* correlations, size_t count, const datamunge_text* labels, size_t n_labels,
    const datamunge_plot_CorrelationPlotOptions* options);

DATAMUNGE_C_END
#endif
