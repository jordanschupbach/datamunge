/** @file mmrm.h
 *  @brief Mixed models for repeated measures: Gaussian GLS with an unstructured within-subject
 *         visit covariance, fitted by profiled ML or REML in log-Cholesky coordinates.
 *
 *  C++: datamunge/stats/mmrm.hpp wraps this API (datamunge::stats::fit_mmrm, MMRMFit).
 */
#ifndef DATAMUNGE_STATS_MMRM_H
#define DATAMUNGE_STATS_MMRM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Numerical outcome (matches datamunge::stats::MMRMStatus). */
typedef enum datamunge_stats_MMRMStatus {
  DATAMUNGE_STATS_MMRM_CONVERGED = 0,        /**< Covariance score reached the tolerance. */
  DATAMUNGE_STATS_MMRM_ITERATION_LIMIT = 1,  /**< The best candidate reached the update limit. */
  DATAMUNGE_STATS_MMRM_NUMERICAL_FAILURE = 2 /**< The best candidate failed the line search. */
} datamunge_stats_MMRMStatus;

/** @brief Controls (C++ defaults: REML, 400, 1e-9). */
typedef struct datamunge_stats_MMRMOptions {
  int reml;              /**< Nonzero for restricted likelihood, zero for ML. */
  size_t max_iterations; /**< Accepted covariance updates per starting point (positive). */
  double tolerance;      /**< Covariance-score tolerance per observed row, in (0, 1). */
} datamunge_stats_MMRMOptions;

/** @brief Fit (arrays library-allocated; release with datamunge_stats_MMRMFit_clear()). */
typedef struct datamunge_stats_MMRMFit {
  size_t p;                 /**< Fixed effects. */
  size_t q;                 /**< Visit levels. */
  size_t n;                 /**< Observed rows. */
  double* coefficients;     /**< p fixed effects. */
  double* covariance;       /**< p x p row-major fixed-effect covariance. */
  size_t* visit_levels;     /**< q ascending visit labels. */
  double* visit_covariance; /**< q x q row-major within-subject covariance. */
  double* fitted;           /**< n marginal fitted means. */
  double log_likelihood;    /**< Profiled ML or restricted log likelihood. */
  int status;               /**< A datamunge_stats_MMRMStatus. */
} datamunge_stats_MMRMFit;

/** @brief Releases @p fit and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_MMRMFit_clear(datamunge_stats_MMRMFit* fit);

/** @brief Fits an MMRM with fixed @p design (n x p), @p response, @p subject and @p visit labels.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("mmrm: invalid fixed design, observations, labels
 *          or controls", "mmrm: at least two subjects are needed", "mmrm: each subject and visit require a
 *          unique row", "mmrm: each pair of visits requires joint observations", "mmrm: no residual
 *          variation", "mmrm: zero fixed design column", "mmrm: aliased fixed design", "mmrm: a visit has
 *          no residual variation"); DATAMUNGE_LENGTH_ERROR ("mmrm: covariance or design exceeds storage
 *          capacity", "mmrm: likelihood information exceeds storage capacity"); DATAMUNGE_RUNTIME_ERROR
 *          ("mmrm: no usable positive-definite fit was found"); DATAMUNGE_OVERFLOW ("mmrm: result exceeds
 *          the finite reporting range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_mmrm(datamunge_cmat_f64 design, const double* response,
                                                         size_t response_size, const size_t* subject,
                                                         size_t subject_size, const size_t* visit, size_t visit_size,
                                                         const datamunge_stats_MMRMOptions* options,
                                                         datamunge_stats_MMRMFit* out);

/** @brief Fits visit means (an indicator design in ascending visit order).
 *  @return As datamunge_stats_fit_mmrm(), plus DATAMUNGE_INVALID_ARGUMENT ("mmrm: response and labels
 *          must have the same nonzero length") and DATAMUNGE_LENGTH_ERROR ("mmrm: fixed design exceeds
 *          storage capacity"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_mmrm_means(const double* response, size_t response_size,
                                                               const size_t* subject, size_t subject_size,
                                                               const size_t* visit, size_t visit_size,
                                                               const datamunge_stats_MMRMOptions* options,
                                                               datamunge_stats_MMRMFit* out);

/** @brief Marginal means design * coefficients (accumulated in long double) into @p out (design.rows).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("mmrm: incompatible prediction design");
 *          DATAMUNGE_OVERFLOW ("mmrm: result exceeds the finite reporting range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_mmrm_predict(const double* coefficients, size_t p,
                                                             datamunge_cmat_f64 design, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MMRM_H */
