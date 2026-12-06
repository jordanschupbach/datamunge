/** @file compositional_plots.h
 *  @brief Native ternary, centered log-ratio and balance plots.
 *  C++: datamunge/stats/compositional_plots.hpp.
 */
#ifndef DATAMUNGE_STATS_COMPOSITIONAL_PLOTS_H
#define DATAMUNGE_STATS_COMPOSITIONAL_PLOTS_H

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Draws a ternary plot with compositional centers and group regions.
 *  Groups of at least four rows get Hotelling confidence and prediction
 *  regions computed in isometric log-ratio coordinates and mapped back.
 *  @param plot Destination builder, normally empty. It copies plotted data.
 *  @param x Strictly positive finite compositions, with exactly three columns.
 *  @param parts Three corner labels in bottom-left, bottom-right, top order.
 *  @param groups Optional group names, one per row when supplied.
 *  @param group_count Length of groups, or zero for a single series.
 *  @param level Coverage in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY or an underlying plot or distribution error.
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 3, 3, 2, 1};
 *  const datamunge_text corners[] = {datamunge_text_of("a"), datamunge_text_of("b"), datamunge_text_of("c")};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_stats_plot_ternary(&builder, datamunge_cmat_f64_of(x, 2, 3), corners, NULL, 0, .95);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 *  @par References
 *  V. Pawlowsky-Glahn, J. J. Egozcue and R. Tolosana-Delgado (2015),
 *  Modelling and Analysis of Compositional Data.
 *  https://doi.org/10.1002/9781119003144
 *  @see datamunge_stats_ilr(), datamunge_stats_ternary_frame()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_ternary(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 x,
    const datamunge_text parts[3], const datamunge_text* groups, size_t group_count, double level);

/** @brief Draws a covariance biplot of centered log-ratio coordinates.
 *  Uses standardized first-two component scores and uniformly stretches
 *  the part loading rays so relative lengths and distances are preserved.
 *  @param plot Destination builder, normally empty. It copies plotted data.
 *  @param x Strictly positive finite compositions, at least three rows and three columns.
 *  @param parts One label per column.
 *  @param part_count Number of part labels.
 *  @param groups Optional group names, one per row when supplied.
 *  @param group_count Length of groups, or zero for a single series.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY or an underlying plot or eigenanalysis error.
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 3, 3, 2, 1, 1, 3, 2};
 *  const datamunge_text parts[] = {datamunge_text_of("a"), datamunge_text_of("b"), datamunge_text_of("c")};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_stats_plot_clr_biplot(&builder, datamunge_cmat_f64_of(x, 3, 3), parts, 3, NULL, 0);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 *  @par References
 *  J. Aitchison and M. Greenacre (2002), Biplots of compositional data.
 *  https://doi.org/10.1111/1467-9876.00275
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_clr_biplot(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 x,
    const datamunge_text* parts, size_t part_count, const datamunge_text* groups, size_t group_count);

/** @brief Draws a sequential binary partition with balance variances and group means.
 *  Denominators appear on the left of each node, numerators on the right.
 *  Each node shows its quartiles and median on a common horizontal scale.
 *  @param plot Destination builder, normally empty. It copies plotted data.
 *  @param x Strictly positive finite compositions with at least two rows and two parts.
 *  @param partition Parts by parts-minus-one signs in {-1, 0, 1}, forming a binary partition.
 *  @param parts One label per column.
 *  @param part_count Number of part labels.
 *  @param groups Optional group names, one per row when supplied.
 *  @param group_count Length of groups, or zero for a single series.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY or an underlying plot error.
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 3, 3, 2, 1};
 *  const double signs[] = {1, 0, -1, 1, -1, -1};
 *  const datamunge_text parts[] = {datamunge_text_of("a"), datamunge_text_of("b"), datamunge_text_of("c")};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_stats_plot_balance_dendrogram(&builder, datamunge_cmat_f64_of(x, 2, 3),
 *        datamunge_cmat_f64_of(signs, 3, 2), parts, 3, NULL, 0);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 *  @par References
 *  J. J. Egozcue and V. Pawlowsky-Glahn (2005), Groups of parts and their balances in compositional data analysis.
 *  https://doi.org/10.1007/s11004-005-7381-9
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_balance_dendrogram(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 x, datamunge_cmat_f64 partition, const datamunge_text* parts, size_t part_count,
    const datamunge_text* groups, size_t group_count);

DATAMUNGE_C_END
#endif
