#ifndef DATAMUNGE_PLOT_SANKEY_H
#define DATAMUNGE_PLOT_SANKEY_H

/** @file sankey.h
 *  @brief Sankey and alluvial plots of flows through categorical stages.
 *  C++: graph_charts.hpp.
 */
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed labels in one categorical stage. */
typedef struct datamunge_plot_FlowStage {
  const datamunge_text* labels; /**< Label bytes, in stage order. */
  size_t count;                 /**< Number of labels. */
} datamunge_plot_FlowStage;

/** @brief Flow from a node in one stage to a node in the next stage. */
typedef struct datamunge_plot_SankeyFlow {
  size_t stage; /**< Index of the source stage. */
  size_t from;  /**< Source node index. */
  size_t to;    /**< Target node index. */
  double value; /**< Nonnegative band weight. */
  size_t group; /**< Color index, or SIZE_MAX to use the source node color. */
} datamunge_plot_SankeyFlow;

/** @brief Draws Sankey bands with node heights set by the greater of inflow and outflow.
 *  @param plot Destination builder, typically a fresh plot.
 *  @param stages Borrowed labels in each stage.
 *  @param count Number of stages, at least two.
 *  @param flows Borrowed bands between consecutive stages.
 *  @param n_flows Number of flows.
 *  @param palette Borrowed colors, cycled by node or group index.
 *  @param n_colors Number of colors, or zero for the default palette.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or a builder error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_text start = datamunge_text_of("a"), end = datamunge_text_of("b");
 *  const datamunge_plot_FlowStage stages[] = {{&start, 1}, {&end, 1}};
 *  const datamunge_plot_SankeyFlow flow = {0, 0, 0, 3, SIZE_MAX};
 *  datamunge_plot_sankey(&builder, stages, 2, &flow, 1, NULL, 0);
 *  @endcode
 *  @see datamunge_plot_alluvial()
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_sankey(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_FlowStage* stages, size_t count, const datamunge_plot_SankeyFlow* flows, size_t n_flows,
    const datamunge_plot_RGB* palette, size_t n_colors);

/** @brief Counts transitions between per-item labels, grouping by the first-stage label.
 *  @param plot Destination builder, typically a fresh plot.
 *  @param assignments Borrowed stage rows with one label per item, in the same item order.
 *  @param count Number of stages, at least two.
 *  @param titles Optional borrowed stage headings.
 *  @param n_titles Number of headings. Extra headings are ignored.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or a builder error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_text a[] = {datamunge_text_of("a"), datamunge_text_of("b")};
 *  const datamunge_text b[] = {datamunge_text_of("x"), datamunge_text_of("x")};
 *  const datamunge_plot_FlowStage rows[] = {{a, 2}, {b, 2}};
 *  datamunge_plot_alluvial(&builder, rows, 2, NULL, 0);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_alluvial(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_FlowStage* assignments, size_t count, const datamunge_text* titles, size_t n_titles);

DATAMUNGE_C_END
#endif
