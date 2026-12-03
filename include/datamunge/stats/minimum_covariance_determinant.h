/** @file minimum_covariance_determinant.h
 *  @brief Minimum covariance determinant (MCD) robust location and scatter: exhaustive search or
 *         FAST-MCD concentration steps, Gaussian consistency factors and one-step reweighting.
 *
 *  C++: datamunge/stats/minimum_covariance_determinant.hpp wraps this API.
 *
 *  Reference: P. J. Rousseeuw and K. Van Driessen (1999), A fast algorithm for the minimum
 *  covariance determinant estimator, Technometrics 41(3), 212-223.
 */
#ifndef DATAMUNGE_STATS_MINIMUM_COVARIANCE_DETERMINANT_H
#define DATAMUNGE_STATS_MINIMUM_COVARIANCE_DETERMINANT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Search controls (C++ defaults: 0, 25000, 128, 50, 0.975, 5489). */
typedef struct datamunge_stats_MCDOptions {
  size_t support_size;         /**< Raw subset rows; 0 uses p + (n - p + 1) / 2. */
  size_t exact_subset_limit;   /**< Enumerate all subsets when their number fits this limit. */
  size_t random_starts;        /**< Elemental starts for the concentration search. */
  size_t max_c_steps;          /**< Concentration steps per retained start (positive). */
  double reweight_probability; /**< Chi-square probability cutoff for reweighting, in (0, 1). */
  uint64_t seed;               /**< std::mt19937_64 seed of the elemental starts. */
} datamunge_stats_MCDOptions;

/** @brief Estimates (arrays library-allocated; release with datamunge_stats_MCDResult_clear()). */
typedef struct datamunge_stats_MCDResult {
  size_t p;                           /**< Dimension. */
  size_t n;                           /**< Observations. */
  double* raw_location;               /**< p raw subset means. */
  double* raw_covariance;             /**< p x p row-major corrected raw covariance. */
  size_t* support;                    /**< support_count sorted rows of the selected subset. */
  size_t support_count;               /**< Subset size h. */
  double* raw_squared_distances;      /**< n distances from the corrected raw fit. */
  double* location;                   /**< p reweighted means. */
  double* covariance;                 /**< p x p row-major corrected reweighted covariance. */
  size_t* reweighted_rows;            /**< reweighted_count sorted rows meeting the cutoff. */
  size_t reweighted_count;            /**< Rows kept by reweighting. */
  double* squared_distances;          /**< n distances from the corrected reweighted fit. */
  double raw_consistency_factor;      /**< Raw covariance factor. */
  double reweight_consistency_factor; /**< Reweighted covariance factor. */
  double reweight_cutoff;             /**< Squared-distance cutoff. */
  int exact_search;                   /**< Nonzero when all subsets were considered. */
  int converged;                      /**< Nonzero when the search finished or stabilized. */
} datamunge_stats_MCDResult;

/** @brief Releases @p r and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_MCDResult_clear(datamunge_stats_MCDResult* r);

/** @brief MCD estimates of the rows of @p observations (n x p).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("minimum covariance determinant: invalid data or
 *          search controls", "minimum covariance determinant: support must exceed dimension and fit the
 *          sample"); DATAMUNGE_LENGTH_ERROR ("minimum covariance determinant: dense workspace exceeds
 *          storage capacity"); DATAMUNGE_DOMAIN_ERROR ("minimum covariance determinant: a feature has no
 *          variation", "...: a selected support has singular scatter", "...: an elemental start reached
 *          a singular support", "...: too few reweighted rows for full scatter", "...: reweighted scatter
 *          is singular"); DATAMUNGE_OVERFLOW ("...: fitted value exceeds finite reporting range", "...:
 *          covariance variance underflows double precision"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_minimum_covariance_determinant(
    datamunge_cmat_f64 observations, const datamunge_stats_MCDOptions* options, datamunge_stats_MCDResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MINIMUM_COVARIANCE_DETERMINANT_H */
