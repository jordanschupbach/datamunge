/** @file sammon_mapping.h
 *  @brief Seeded Sammon mapping and embedding plots. C++: datamunge/stats/sammon_mapping.hpp.
 */
#ifndef DATAMUNGE_STATS_SAMMON_MAPPING_H
#define DATAMUNGE_STATS_SAMMON_MAPPING_H

#include <datamunge/plot/plot.h>
#include <datamunge/stats/detail/knn_common.h>

DATAMUNGE_C_BEGIN

/** @brief Controls for nonlinear scaling by weighted distance stress.
 *  @par Example
 *  @code
 *  const datamunge_stats_SammonMappingOptions options = {
 *      2, .3, 500, 1e-9, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42};
 *  (void)options;
 *  @endcode
 */
typedef struct datamunge_stats_SammonMappingOptions {
  size_t n_components; /**< Requested axes, from one through retained rows minus one. */
  double learning_rate; /**< Positive pseudo-Newton step multiplier. */
  size_t max_iterations; /**< Sweep limit. Zero keeps the initialized coordinates. */
  double tolerance; /**< Stop below this relative improvement when stress decreases. */
  datamunge_stats_DistanceMetric metric; /**< Euclidean or Manhattan input distance. */
  uint64_t seed; /**< Seed for the MT19937-64 polar jitter stream. */
} datamunge_stats_SammonMappingOptions;

/** @brief Owned coordinates and fit diagnostics.
 *  @par Example
 *  @code
 *  datamunge_stats_SammonMappingFit fit = {0};
 *  datamunge_stats_SammonMappingFit_clear(&fit);
 *  @endcode
 */
typedef struct datamunge_stats_SammonMappingFit {
  size_t observations;   /**< Number of complete observations. */
  size_t n_components;   /**< Number of embedding columns. */
  size_t iterations_run; /**< Number of completed sweeps. */
  size_t* kept_rows;      /**< Original row indices in retained order. */
  double* embedding;     /**< Row-major observations by n_components coordinate matrix. */
  double stress;         /**< Final weighted distance stress. */
} datamunge_stats_SammonMappingFit;

/** @brief Releases an owned fit and resets it to zero.
 *  @param fit A library-created or zero-initialized fit, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_SammonMappingFit fit = {0};
 *  datamunge_stats_SammonMappingFit_clear(&fit);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_SammonMappingFit_clear(datamunge_stats_SammonMappingFit* fit);

/** @brief Validates fitting options before feature data is inspected.
 *  @param features Number of selected columns.
 *  @param options Required fitting controls.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for missing or invalid controls.
 *  @par Example
 *  @code
 *  const datamunge_stats_SammonMappingOptions options = {
 *      1, .3, 20, 1e-9, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42};
 *  datamunge_stats_sammon_mapping_check(1, &options);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_sammon_mapping_check(size_t features,
    const datamunge_stats_SammonMappingOptions* options);

/** @brief Minimizes weighted distance stress with simultaneous pseudo-Newton sweeps.
 *  Drops incomplete rows. Distances below 1e-10 are floored for the fit.
 *  Initializes with a seeded polar normal stream with standard deviation 0.01.
 *  @param values Borrowed per-feature arrays of nrows values each.
 *  @param valid Optional validity arrays. A NULL array or entry means that column is complete.
 *  @param features Number of selected columns.
 *  @param nrows Number of input rows.
 *  @param options Required step, dimension, metric and seed settings.
 *  @param out Receives an owned fit or a zero result on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2};
 *  const double* columns[] = {x};
 *  const datamunge_stats_SammonMappingOptions options = {
 *      1, .3, 100, 1e-9, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, 42};
 *  datamunge_stats_SammonMappingFit fit = {0};
 *  if (datamunge_stats_fit_sammon_mapping(columns, NULL, 1, 3, &options, &fit) == DATAMUNGE_OK)
 *    printf("%zu\n", fit.observations); // 3
 *  datamunge_stats_SammonMappingFit_clear(&fit);
 *  @endcode
 *  @par References
 *  J. W. Sammon Jr. (1969). A nonlinear mapping for data structure analysis.
 *  https://doi.org/10.1109/T-C.1969.222678
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_sammon_mapping(const double* const* values,
    const uint8_t* const* valid, size_t features, size_t nrows, const datamunge_stats_SammonMappingOptions* options,
    datamunge_stats_SammonMappingFit* out);

/** @brief Draws two fitted axes, optionally grouping by sorted labels.
 *  @param plot Destination builder, which copies the scene data.
 *  @param embedding Borrowed fitted coordinates.
 *  @param dimension_x Zero-based horizontal axis.
 *  @param dimension_y Zero-based vertical axis.
 *  @param labels One label per row, or NULL for a single series.
 *  @param label_count Number of labels, or zero with NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY or a builder error.
 *  @par Example
 *  @code
 *  const double xy[] = {0, 1, 1, 0};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_stats_sammon_mapping_plot_embedding(&builder, datamunge_cmat_f64_of(xy, 2, 2), 0, 1, NULL, 0);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_sammon_mapping_plot_embedding(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 embedding, size_t dimension_x, size_t dimension_y, const datamunge_text* labels,
    size_t label_count);

DATAMUNGE_C_END
#endif
