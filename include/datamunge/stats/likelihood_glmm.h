/** @file likelihood_glmm.h
 *  @brief Maximum-likelihood binomial-logit and Poisson-log GLMMs with one Gaussian random
 *         intercept, integrated by the Laplace approximation or adaptive Gauss-Hermite quadrature.
 *
 *  Each group integral is centred at the conditional mode of the standardized random intercept
 *  and scaled by its curvature; scores differentiate through the mode and the scale. Fixed
 *  effects are fitted on max-scaled columns with long double BFGS (likelihood_bfgs.h) from the
 *  fixed-effect fit and three log-SD starts; the observed information comes from a fourth-order
 *  central difference of the score.
 *
 *  C++: datamunge/stats/likelihood_glmm.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_LIKELIHOOD_GLMM_H
#define DATAMUNGE_STATS_LIKELIHOOD_GLMM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/glmm.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Fit outcome (C++ `LikelihoodGLMMStatus`; same values). */
typedef enum datamunge_stats_LikelihoodGLMMStatus {
  DATAMUNGE_STATS_LIKELIHOOD_GLMM_CONVERGED = 0,        /**< Interior fit with observed-information covariance. */
  DATAMUNGE_STATS_LIKELIHOOD_GLMM_ZERO_VARIANCE = 1,    /**< The fixed-effect model was selected. */
  DATAMUNGE_STATS_LIKELIHOOD_GLMM_ITERATION_LIMIT = 2,  /**< The selected candidate ran out of updates. */
  DATAMUNGE_STATS_LIKELIHOOD_GLMM_NUMERICAL_FAILURE = 3 /**< Optimization or information failure. */
} datamunge_stats_LikelihoodGLMMStatus;

/** @brief Controls (C++ `LikelihoodGLMMOptions`; defaults binomial, 15, none, none, 300, 1e-9). */
typedef struct datamunge_stats_LikelihoodGLMMOptions {
  datamunge_stats_GLMMFamily family; /**< Binomial (logit) or Poisson (log). */
  size_t quadrature_points;          /**< 1 is Laplace; 2..48 adaptive Gauss-Hermite. */
  const size_t* trials;              /**< Binomial trials per row, or NULL (one trial). */
  size_t ntrials;                    /**< Number of trials (0 when NULL). */
  const double* offset;              /**< Link-scale offsets, or NULL (zero). */
  size_t noffset;                    /**< Number of offsets (0 when NULL). */
  size_t max_iterations;             /**< Accepted updates per start. */
  double tolerance;                  /**< Per-observation score tolerance in (0, 1). */
} datamunge_stats_LikelihoodGLMMOptions;

/** @brief A fit (C++ `LikelihoodGLMMFit`); arrays are owned (datamunge_stats_LikelihoodGLMMFit_free()). */
typedef struct datamunge_stats_LikelihoodGLMMFit {
  datamunge_stats_GLMMFamily family;           /**< Conditional family. */
  double* coefficients;                        /**< Fixed effects in design order. */
  size_t ncoefficients;                        /**< p. */
  double random_intercept_sd;                  /**< Random-intercept SD (0 at the boundary). */
  size_t* group_levels;                        /**< Sorted group labels. */
  double* group_modes;                         /**< Conditional modes in level order. */
  size_t ngroups;                              /**< Number of levels. */
  double* fitted;                              /**< Conditional fitted probabilities or means. */
  size_t nfitted;                              /**< n. */
  double log_likelihood;                       /**< Integrated log likelihood. */
  double* covariance;                          /**< Row-major covariance (fixed effects, then SD), or NULL. */
  size_t covariance_dim;                       /**< Its dimension (0 when unavailable). */
  datamunge_stats_LikelihoodGLMMStatus status; /**< Outcome. */
} datamunge_stats_LikelihoodGLMMFit;

/** @brief Releases a fit's arrays and zeroes it (NULL is accepted). */
DATAMUNGE_C_API void datamunge_stats_LikelihoodGLMMFit_free(datamunge_stats_LikelihoodGLMMFit* fit);

/** @brief Fits the model.
 *  @param design n x p row-major finite fixed design (full column rank).  @param n Rows.  @param p Columns.
 *  @param counts Successes or counts.  @param ncounts Their number (n).
 *  @param groups Group label per row.  @param ngroups Their number (n).
 *  @param options Controls.  @param out Receives the fit.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("likelihood GLMM: invalid designs, family or controls",
 *          "likelihood GLMM: binomial successes exceed trials or trials are zero", "likelihood GLMM: need
 *          outcome variation and at least two groups", "likelihood GLMM: zero fixed design column",
 *          "likelihood GLMM: rank-deficient fixed design"); DATAMUNGE_LENGTH_ERROR ("likelihood GLMM:
 *          coefficient information exceeds storage capacity"); DATAMUNGE_RUNTIME_ERROR ("likelihood GLMM:
 *          invalid Gauss–Hermite rule", "likelihood GLMM: no usable fixed or random-effect candidate");
 *          DATAMUNGE_OVERFLOW ("likelihood GLMM: result exceeds finite reporting range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_likelihood_glmm(
    const double* design, size_t n, size_t p, const size_t* counts, size_t ncounts, const size_t* groups,
    size_t ngroups, const datamunge_stats_LikelihoodGLMMOptions* options, datamunge_stats_LikelihoodGLMMFit* out);

/** @brief Conditional predictions: inverse link of offset + x'beta + the mode of a known group (an
 *         unseen group, or no groups, uses zero).
 *  @param family Family.  @param coefficients Fixed effects.  @param ncoefficients Their number.
 *  @param levels Sorted group labels.  @param nlevels Their number.  @param modes Group modes.
 *  @param nmodes Their number.  @param design m x cols row-major rows.  @param m Rows.  @param cols Columns.
 *  @param groups Group per row or NULL.  @param ngroups 0 or m.  @param offset Offsets or NULL.
 *  @param noffset 0 or m.  @param out Receives m predictions.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("likelihood GLMM: invalid prediction input") or
 *          DATAMUNGE_OVERFLOW ("likelihood GLMM: result exceeds finite reporting range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_likelihood_glmm_predict(
    datamunge_stats_GLMMFamily family, const double* coefficients, size_t ncoefficients, const size_t* levels,
    size_t nlevels, const double* modes, size_t nmodes, const double* design, size_t m, size_t cols,
    const size_t* groups, size_t ngroups, const double* offset, size_t noffset, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LIKELIHOOD_GLMM_H */
