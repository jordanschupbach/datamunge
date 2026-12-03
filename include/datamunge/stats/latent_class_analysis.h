/** @file latent_class_analysis.h
 *  @brief Latent class analysis of categorical items by EM with random restarts (as R's poLCA),
 *         with missing responses coded -1.
 *
 *  C++: datamunge/stats/latent_class_analysis.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_LATENT_CLASS_ANALYSIS_H
#define DATAMUNGE_STATS_LATENT_CLASS_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief EM controls (C++ defaults: 2 classes, 16 starts, 1000 iterations, 1e-10, seed 1). */
typedef struct datamunge_stats_LatentClassOptions {
  size_t classes;            /**< Number of latent classes. */
  size_t starts;             /**< Randomized starting models. */
  size_t max_iterations;     /**< Maximum EM updates per start. */
  double relative_tolerance; /**< Relative log-likelihood tolerance in (0, 1). */
  uint64_t seed;             /**< Seed of the MT19937-64 engine drawing the starting item probabilities. */
} datamunge_stats_LatentClassOptions;

/** @brief Fitted model; arrays are library-allocated (release with
 *  datamunge_stats_LatentClassFit_clear()). Classes are in decreasing order of probability. */
typedef struct datamunge_stats_LatentClassFit {
  double* class_probabilities; /**< classes mixing proportions. */
  size_t classes;              /**< Number of classes. */
  double* item_probabilities;  /**< Per item j, a classes x levels[j] row-major block, blocks in item order. */
  size_t categories;           /**< Sum of the levels (each block has classes * levels[j] entries). */
  double* posterior;           /**< rows x classes posterior class probabilities (row-major). */
  size_t rows;                 /**< Input rows. */
  double log_likelihood;       /**< Observed-data log likelihood. */
  size_t iterations;           /**< Completed EM updates of the selected start. */
  int converged;               /**< Nonzero when the selected start met the tolerance. */
} datamunge_stats_LatentClassFit;

/** @brief Releases the arrays of @p fit and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_LatentClassFit_clear(datamunge_stats_LatentClassFit* fit);

/** @brief Fits a latent class model to @p responses (rows x items, levels 0..levels[j]-1 or -1 for
 *         missing). Starting item probabilities are normalized Exp(1) draws (+ long double epsilon)
 *         from datamunge_random_exponential() over MT19937-64.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("latent class analysis: invalid dimensions or EM
 *          controls", "...: invalid number of response levels", "...: response is outside its declared
 *          levels", "...: every item requires observed responses", "...: classes exceed informative
 *          rows"); DATAMUNGE_LENGTH_ERROR ("...: too many response levels", "...: dense workspace
 *          exceeds storage capacity"); DATAMUNGE_RUNTIME_ERROR ("...: no finite observed
 *          likelihood"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_latent_class_analysis(
    datamunge_cmat_i32 responses, const size_t* levels, size_t item_count,
    const datamunge_stats_LatentClassOptions* options, datamunge_stats_LatentClassFit* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LATENT_CLASS_ANALYSIS_H */
