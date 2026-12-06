/** @file embedding_scatter.h
 *  @brief Private scatter builder for embedding models with Dim-axis labels.
 */
#ifndef DATAMUNGE_STATS_DETAIL_EMBEDDING_SCATTER_H
#define DATAMUNGE_STATS_DETAIL_EMBEDDING_SCATTER_H

#include <datamunge/plot/plot.h>
#include <stdbool.h>

/** @brief Draws two embedding columns, optionally grouped by ordered labels.
 *  @param plot Destination builder, which copies the layers and text.
 *  @param embedding Borrowed coordinates.
 *  @param dimension_x Zero-based horizontal column.
 *  @param dimension_y Zero-based vertical column.
 *  @param labels Optional group labels, one per row when supplied.
 *  @param label_count Number of labels, zero with NULL.
 *  @param group_markers Whether to vary marker shapes by group.
 *  @param title Text for the plot title.
 *  @param caller Name used in diagnostics.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT,
 *          DATAMUNGE_NO_MEMORY, or a builder failure.
 */
datamunge_status datamunge_stats_detail_embedding_scatter(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 embedding, size_t dimension_x, size_t dimension_y, const datamunge_text* labels,
    size_t label_count, bool group_markers, const char* title, const char* caller);

#endif
