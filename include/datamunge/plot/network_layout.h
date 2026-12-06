/** @file network_layout.h
 *  @brief Native circular, layered and force-directed graph layouts and network plots.
 *  C++: datamunge/plot/graph_charts.hpp.
 */
#ifndef DATAMUNGE_PLOT_NETWORK_LAYOUT_H
#define DATAMUNGE_PLOT_NETWORK_LAYOUT_H

#include <datamunge/plot/diagram.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Node placement for a weighted adjacency matrix. */
typedef enum datamunge_plot_NetworkLayout {
  DATAMUNGE_PLOT_NETWORK_FORCE = 0, /**< Fruchterman–Reingold spring placement. */
  DATAMUNGE_PLOT_NETWORK_CIRCULAR, /**< Regular circle in input order. */
  DATAMUNGE_PLOT_NETWORK_LAYERED /**< Longest-path layers with barycentric ordering for acyclic graphs. */
} datamunge_plot_NetworkLayout;

/** @brief Layout, labels and edge styling of a native network plot. */
typedef struct datamunge_plot_NetworkOptions {
  const datamunge_text* labels; /**< Borrowed node labels, or NULL for indexed labels. */
  size_t n_labels; /**< Zero or one label per node. */
  datamunge_plot_NetworkLayout layout; /**< Node placement algorithm. */
  bool directed; /**< Draw arrows and use both halves of the matrix. */
  double max_edge_width; /**< Stroke width of the strongest edge in pixels. */
  bool signed_colors; /**< Color positive and negative edges differently. */
  const datamunge_plot_RGB* node_colors; /**< Borrowed per-node colors, or NULL for the default. */
  size_t n_colors; /**< Zero or one color per node. */
  uint32_t seed; /**< Force-layout seed. */
} datamunge_plot_NetworkOptions;

/** @brief Places nodes from a square signed adjacency matrix.
 *  @param adjacency Borrowed rows. A nonzero entry represents an edge.
 *  @param count Number of nodes and length of each row.
 *  @param layout Placement algorithm. Unknown values select the force layout.
 *  @param seed Seed for the force layout's MT19937 starting positions.
 *  @param iterations Number of force-layout updates.
 *  @param out Receives count points. May be NULL when count is zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (malformed matrix or cyclic layered graph),
 *          DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const double weights[] = {0, 1, 1, 0};
 *  const datamunge_cvec_f64 rows[] = {datamunge_cvec_f64_of(weights, 2),
 *                                      datamunge_cvec_f64_of(weights + 2, 2)};
 *  datamunge_plot_DiagramPoint points[2];
 *  datamunge_plot_network_layout(rows, 2, DATAMUNGE_PLOT_NETWORK_CIRCULAR, 1, 0, points);
 *  // The first and second x coordinates are 1 and -1.
 *  @endcode
 *  @par References
 *  - T. M. J. Fruchterman and E. M. Reingold (1991). Graph Drawing by Force-directed Placement.
 *    Software: Practice and Experience 21(11), 1129–1164.
 *  - K. Sugiyama, S. Tagawa and M. Toda (1981). Methods for Visual Understanding of Hierarchical
 *    System Structures. IEEE Transactions on Systems, Man, and Cybernetics 11(2), 109–125.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_network_layout(const datamunge_cvec_f64* adjacency, size_t count,
    datamunge_plot_NetworkLayout layout, uint32_t seed, size_t iterations, datamunge_plot_DiagramPoint* out);

/** @brief Draws weighted edges, node markers and labels with axes hidden.
 *  @param plot Destination builder, typically a fresh plot.
 *  @param adjacency Borrowed square matrix, with upper-triangle precedence for undirected graphs.
 *  @param count Node count.
 *  @param options Settings, or NULL for an undirected force layout with signed colors.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  @code{.c}
 *  const double weights[] = {0, 1, 1, 0};
 *  const datamunge_cvec_f64 rows[] = {datamunge_cvec_f64_of(weights, 2),
 *                                      datamunge_cvec_f64_of(weights + 2, 2)};
 *  datamunge_plot_network_plot(&builder, rows, 2, NULL);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_network_plot(datamunge_plot_PlotBuilder* plot,
    const datamunge_cvec_f64* adjacency, size_t count, const datamunge_plot_NetworkOptions* options);

DATAMUNGE_C_END
#endif
