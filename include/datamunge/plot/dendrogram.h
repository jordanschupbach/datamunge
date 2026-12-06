#ifndef DATAMUNGE_PLOT_DENDROGRAM_H
#define DATAMUNGE_PLOT_DENDROGRAM_H

/** @file dendrogram.h
 *  @brief Average linkage, binary merge trees and their dendrograms.
 *  C++: graph_charts.hpp.
 */
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief One binary merge. Leaves are numbered first, then nodes in merge order. */
typedef struct datamunge_plot_DendrogramMerge {
  size_t left;   /**< First child id. */
  size_t right;  /**< Second child id. */
  double height; /**< Height of the join. */
} datamunge_plot_DendrogramMerge;

/** @brief Appearance and optional cut of a dendrogram. */
typedef struct datamunge_plot_DendrogramOptions {
  const datamunge_text* labels;       /**< Borrowed labels in leaf-id order. */
  size_t n_labels;                    /**< Zero selects numbered labels. */
  double cut_height;                  /**< NaN disables the cut. */
  bool horizontal;                    /**< Heights on the x axis instead of y. */
  const datamunge_plot_RGB* palette;  /**< Borrowed colors for clusters. */
  size_t n_colors;                    /**< Zero selects the default palette. */
  datamunge_plot_RGB color;           /**< Color of branches above the cut. */
} datamunge_plot_DendrogramOptions;

/** @brief Performs average-linkage agglomeration using a square distance matrix.
 *  @param distances Borrowed rows of the symmetric distance matrix with a zero diagonal.
 *  @param count Number of rows and columns.
 *  @param out Receives count − 1 merges when count is positive.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a malformed matrix,
 *          DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const double d[] = {0, 1, 4, 1, 0, 3, 4, 3, 0};
 *  const datamunge_cvec_f64 rows[] = {{d, 3, 1}, {d + 3, 3, 1}, {d + 6, 3, 1}};
 *  datamunge_plot_DendrogramMerge merges[2];
 *  datamunge_plot_average_linkage(rows, 3, merges); // heights 1 and 3.5
 *  @endcode
 *  @see datamunge_plot_dendrogram()
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_average_linkage(const datamunge_cvec_f64* distances,
    size_t count, datamunge_plot_DendrogramMerge* out);

/** @brief Lists the leaves from left to right in the merge tree.
 *  @param merges Borrowed binary merges in child-before-parent order.
 *  @param count Number of merges. An empty tree has one leaf.
 *  @param out Receives count + 1 leaf ids.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid tree or output,
 *          DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const datamunge_plot_DendrogramMerge merge = {1, 0, 3};
 *  size_t order[2];
 *  datamunge_plot_dendrogram_order(&merge, 1, order); // 1, 0
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_dendrogram_order(const datamunge_plot_DendrogramMerge* merges,
    size_t count, size_t* out);

/** @brief Assigns cluster ids from a merge tree cut at a given height.
 *  @param merges Borrowed binary merges in child-before-parent order.
 *  @param count Number of merges.
 *  @param height Height cutoff, inclusive.
 *  @param out Receives count + 1 cluster ids, numbered by smallest leaf id.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid tree or output,
 *          DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const datamunge_plot_DendrogramMerge merge = {1, 0, 3};
 *  size_t clusters[2];
 *  datamunge_plot_cut_dendrogram(&merge, 1, 2.5, clusters); // 0, 1
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_cut_dendrogram(const datamunge_plot_DendrogramMerge* merges,
    size_t count, double height, size_t* out);

/** @brief Draws a labelled dendrogram with optional cluster colors and a cut line.
 *  @param plot Destination builder, typically a fresh plot.
 *  @param merges Borrowed binary merges in child-before-parent order.
 *  @param count Positive number of merges.
 *  @param options Appearance and cut, or NULL for numbered leaves with no cut.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY or a builder error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_plot_DendrogramMerge merge = {0, 1, 3};
 *  datamunge_plot_dendrogram(&builder, &merge, 1, NULL);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_dendrogram(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_DendrogramMerge* merges, size_t count, const datamunge_plot_DendrogramOptions* options);

DATAMUNGE_C_END
#endif
