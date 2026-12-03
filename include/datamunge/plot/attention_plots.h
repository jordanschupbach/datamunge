/** @file attention_plots.h
 *  @brief Attention weights as query x key heatmaps per head on one shared scale, and patch
 *         maps spread over image pixels.
 *
 *  C++: datamunge/plot/attention_plots.hpp (`graphics::attention_entropy()`,
 *  `plot_attention_heads()`, `expand_patch_map()`). The C++ wrapper assembles the `RLayout`
 *  from the panels built here.
 */
#ifndef DATAMUNGE_PLOT_ATTENTION_PLOTS_H
#define DATAMUNGE_PLOT_ATTENTION_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One attention head (borrowed): queries x keys weights, row-major. */
typedef struct datamunge_plot_AttentionHead {
  datamunge_text title;   /**< Panel title. */
  const double* weights;  /**< queries * keys nonnegative weights. */
  size_t n_weights;       /**< Number of weights. */
} datamunge_plot_AttentionHead;

/** @brief Options of datamunge_plot_attention_heads() (borrowed arrays). */
typedef struct datamunge_plot_AttentionHeadsOptions {
  const datamunge_text* query_labels; /**< One per query; NULL / 0 for indices. */
  size_t n_query_labels;              /**< Number of query labels. */
  const datamunge_text* key_labels;   /**< One per key; NULL / 0 for indices. */
  size_t n_key_labels;                /**< Number of key labels. */
  size_t columns;                     /**< Panels per layout row (0: all in one row). */
} datamunge_plot_AttentionHeadsOptions;

/** @brief Mean entropy in bits of the attention rows (each renormalised; zero rows skipped).
 *  @param weights Row-major weights.
 *  @param n Number of weights.
 *  @param keys Keys per row.
 *  @param out Receives the mean entropy over nonzero rows (0 if none).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("attention_entropy: weights must be rows of
 *          keys", "attention_entropy: weights must be nonnegative and finite"). */
DATAMUNGE_C_API datamunge_status datamunge_plot_attention_entropy(const double* weights, size_t n, size_t keys,
                                                                 double* out);

/** @brief Draws each head as a heatmap (queries down, keys across) on one scale from 0 to the
 *         largest weight, the colour bar on the last panel.
 *
 *  Validates everything before writing: on error no panel is changed.
 *  @param heads Heads.
 *  @param n Number of heads (at least one).
 *  @param queries Rows per head.
 *  @param keys Columns per head.
 *  @param options Labels and wrapping (NULL: defaults).
 *  @param panels @p n builders of fresh plots, one per head.
 *  @param rows Receives the layout rows.
 *  @param cols Receives the layout columns.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (the C++ messages), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_attention_heads(const datamunge_plot_AttentionHead* heads, size_t n,
                                                               size_t queries, size_t keys,
                                                               const datamunge_plot_AttentionHeadsOptions* options,
                                                               datamunge_plot_PlotBuilder* panels, size_t* rows,
                                                               size_t* cols);

/** @brief Spreads one value per patch (grid_rows x grid_cols) over height x width pixels.
 *  @param patch_values Patch values in raster order.
 *  @param n Number of patch values (grid_rows * grid_cols).
 *  @param grid_rows Patch rows.
 *  @param grid_cols Patch columns.
 *  @param height Image rows (a multiple of grid_rows).
 *  @param width Image columns (a multiple of grid_cols).
 *  @param out Receives height * width values, row-major; release with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("expand_patch_map: the image sides must be
 *          multiples of the patch grid") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_expand_patch_map(const double* patch_values, size_t n, size_t grid_rows,
                                                                size_t grid_cols, size_t height, size_t width,
                                                                double** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_ATTENTION_PLOTS_H */
