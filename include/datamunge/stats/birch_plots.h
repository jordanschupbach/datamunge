/** @file birch_plots.h
 *  @brief Drawing of a BIRCH cluster-feature tree (C API).
 *
 *  The plot function writes onto a datamunge_plot_PlotBuilder (normally an empty plot).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("plot_birch_tree: no entries", "plot_birch_tree: parents must precede their children",
 *  "plot_birch_tree: one label per leaf subcluster"), plot verb errors and DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/birch_plots.hpp (plot_birch_tree()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_BIRCH_PLOTS_H
#define DATAMUNGE_STATS_BIRCH_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/birch.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Draws a BIRCH cluster-feature tree: leaves along x in order, depth downward, discs
 *         with area proportional to the observation count, edges to the parents
 *         (C++ plot_birch_tree()).
 *  @param p Builder (normally an empty plot).
 *  @param entries Tree structure in preorder (parents precede children).
 *  @param counts Observation count of each entry's feature.
 *  @param n Number of entries (at least one).
 *  @param leaf_labels Optional global label per leaf subcluster (NULL or @p n_labels = 0 for none).
 *  @param n_labels Number of labels: 0 or the number of leaf entries.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for no entries, a parent that does not
 *          precede its child, a label count that differs from the leaf count, or a leaf index
 *          outside the labels; a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_birch_tree(datamunge_plot_PlotBuilder* p,
                                                                const datamunge_stats_BirchTreeEntry* entries,
                                                                const size_t* counts, size_t n,
                                                                const size_t* leaf_labels, size_t n_labels);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_BIRCH_PLOTS_H */
