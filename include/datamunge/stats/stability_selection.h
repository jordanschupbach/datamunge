/** @file stability_selection.h
 *  @brief Subsample selection frequencies across a regularization grid (stability selection).
 *
 *  C++: datamunge/stats/stability_selection.hpp wraps this API.
 *
 *  References: Meinshausen and Buhlmann (2010), Stability selection, J. R. Stat. Soc. B 72.
 */
#ifndef DATAMUNGE_STATS_STABILITY_SELECTION_H
#define DATAMUNGE_STATS_STABILITY_SELECTION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Selector callback: fits one subsample at @p level and returns selected feature indices.
 *  @param predictors The subsample's rows (in original row order) by all features.
 *  @param response The subsample's responses (predictors.rows values).
 *  @param level Regularization level.
 *  @param selected Receives unique zero-based feature indices (datamunge_alloc; the library frees them).
 *  @param count Receives their number.
 *  @param userdata The pointer passed to datamunge_stats_stability_selection().
 *  @return DATAMUNGE_OK, or a failure (with datamunge_error()) that stops the procedure. */
typedef datamunge_status (*datamunge_stats_StabilitySelector)(datamunge_cmat_f64 predictors, const double* response,
                                                              double level, size_t** selected, size_t* count,
                                                              void* userdata);

/** @brief Number, size and threshold of the subsampling (C++ defaults: 100, 0.5, 0.8, seed 1). */
typedef struct datamunge_stats_StabilitySelectionOptions {
  size_t subsamples;          /**< Number of independent draws without replacement. */
  double sample_fraction;     /**< Fraction retained per draw, rounded down, in (0, 1]. */
  double selection_threshold; /**< Inclusive lower bound on the maximum selection frequency, in (0.5, 1]. */
  uint64_t seed;              /**< Seed of the MT19937-64 engine drawing the subsamples. */
} datamunge_stats_StabilitySelectionOptions;

/** @brief Level-specific counts and frequencies; release with datamunge_stats_StabilitySelectionResult_free(). */
typedef struct datamunge_stats_StabilitySelectionResult {
  double* levels;             /**< Regularization grid in supplied order (level_count values). */
  size_t level_count;         /**< Number of levels. */
  size_t features;            /**< Number of features p. */
  uint64_t* counts;           /**< Draws selecting each feature, level_count x features, row-major. */
  double* frequencies;        /**< Selection frequencies, level_count x features, row-major. */
  double* maximum_frequency;  /**< Largest frequency over levels for each feature (features values). */
  size_t* stable_features;    /**< Features meeting the threshold, ascending (NULL when none). */
  size_t stable_count;        /**< Number of stable features. */
  size_t sample_size;         /**< Observations used in each draw. */
} datamunge_stats_StabilitySelectionResult;

/** @brief Releases the arrays of @p result (NULL is allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_StabilitySelectionResult_free(datamunge_stats_StabilitySelectionResult* result);

/** @brief Fits the same grid within each subsample and counts selected features.
 *
 *  Each draw selects floor(n * sample_fraction) rows (all rows for fraction 1) with
 *  datamunge_stats_subsample_draw_rows() and reuses them for every level.
 *  @param predictors Nonempty finite matrix, observations in rows.
 *  @param response Finite responses, one per row.  @param response_size Number of responses.
 *  @param levels Distinct finite nonnegative levels.  @param level_count Number of levels.
 *  @param select The selector (non-NULL).  @param userdata Passed to @p select.
 *  @param options Sampling and threshold controls.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("stability selection: ...") for malformed
 *          data, grid, controls or selector output; DATAMUNGE_LENGTH_ERROR if the grid matrices
 *          exceed storage capacity; the selector's status; or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_stability_selection(
    datamunge_cmat_f64 predictors, const double* response, size_t response_size, const double* levels,
    size_t level_count, datamunge_stats_StabilitySelector select, void* userdata,
    const datamunge_stats_StabilitySelectionOptions* options, datamunge_stats_StabilitySelectionResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_STABILITY_SELECTION_H */
