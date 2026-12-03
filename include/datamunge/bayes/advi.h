/** @file advi.h
 *  @brief Automatic differentiation variational inference (ADVI): a Gaussian approximation on
 *         the unconstrained scale fitted by stochastic gradient ascent on the ELBO.
 *
 *  Each parameter is mapped to the real line by its support transform (identity, shifted log,
 *  or scaled logit). The variational family is mean-field (mean and log-SD per coordinate) or
 *  full-rank (mean and lower Cholesky factor). Gradients use reparameterised Monte Carlo draws;
 *  steps follow the adaptive sequence eta k^(-1/2 + 1e-16) / (1 + sqrt(s)) with s an
 *  exponentially weighted squared gradient. With step_size 0, eta is chosen from
 *  {100, 10, 1, 0.1, 0.01} by the ELBO after adapt_iterations; a candidate whose run fails
 *  (nonfinite values or any callback failure other than DATAMUNGE_NO_MEMORY) is skipped.
 *  Convergence is declared when the mean or median relative ELBO change over a sliding window
 *  falls below the tolerance. All randomness comes from one SplitMix64 engine (library
 *  Box-Muller normals).
 *
 *  C++: datamunge/bayes/advi.hpp wraps this API.
 *
 *  Reference: A. Kucukelbir, D. Tran, R. Ranganath, A. Gelman and D. M. Blei (2017), Automatic
 *  differentiation variational inference, Journal of Machine Learning Research 18(14), 1-45.
 */
#ifndef DATAMUNGE_BAYES_ADVI_H
#define DATAMUNGE_BAYES_ADVI_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Support of one parameter. */
typedef enum datamunge_bayes_SupportKind {
  DATAMUNGE_BAYES_SUPPORT_KIND_REAL = 0,    /**< Identity map. */
  DATAMUNGE_BAYES_SUPPORT_KIND_LOWER = 1,   /**< theta = lower + exp(zeta). */
  DATAMUNGE_BAYES_SUPPORT_KIND_UPPER = 2,   /**< theta = upper - exp(zeta). */
  DATAMUNGE_BAYES_SUPPORT_KIND_INTERVAL = 3 /**< theta = lower + (upper - lower) logistic(zeta). */
} datamunge_bayes_SupportKind;

/** @brief Constraint of one parameter (C++ default: real, 0, 1). */
typedef struct datamunge_bayes_ParameterSupport {
  int kind;     /**< A datamunge_bayes_SupportKind. */
  double lower; /**< Lower bound (lower and interval kinds). */
  double upper; /**< Upper bound (upper and interval kinds). */
} datamunge_bayes_ParameterSupport;

/** @brief Variational family. */
typedef enum datamunge_bayes_AdviFamily {
  DATAMUNGE_BAYES_ADVI_FAMILY_MEAN_FIELD = 0, /**< Independent normals. */
  DATAMUNGE_BAYES_ADVI_FAMILY_FULL_RANK = 1   /**< Multivariate normal with a Cholesky factor. */
} datamunge_bayes_AdviFamily;

/** @brief Settings (C++ defaults: mean field, all real, 1, 100, 10000, 100, 0.01, 0, 50, 1000,
 *         1). */
typedef struct datamunge_bayes_AdviOptions {
  int family;                                        /**< A datamunge_bayes_AdviFamily. */
  const datamunge_bayes_ParameterSupport* supports;  /**< One per parameter, or NULL (all real). */
  size_t support_count;                              /**< 0 or the dimension. */
  size_t gradient_samples;                           /**< Draws per gradient estimate. */
  size_t elbo_samples;                               /**< Draws per ELBO evaluation. */
  size_t max_iterations;                             /**< Iteration limit. */
  size_t eval_every;                                 /**< Iterations between ELBO evaluations. */
  double tolerance;                                  /**< Relative ELBO change for convergence. */
  double step_size;                                  /**< eta; 0 selects it automatically. */
  size_t adapt_iterations;                           /**< Iterations per step-size candidate. */
  size_t output_draws;                               /**< Constrained draws returned. */
  uint64_t seed;                                     /**< SplitMix64 seed. */
} datamunge_bayes_AdviOptions;

/** @brief Library-owned fit. Release with datamunge_bayes_AdviResult_free(). */
typedef struct datamunge_bayes_AdviResult {
  double* mean;         /**< Variational mean (unconstrained scale), dim values. */
  size_t dim;           /**< Parameter dimension. */
  double* cholesky;     /**< Row-major dim x dim lower factor of the covariance. */
  double elbo;          /**< Final ELBO estimate. */
  double* elbo_history; /**< ELBO at each evaluation. */
  size_t elbo_count;    /**< Number of evaluations. */
  double step_size;     /**< eta used. */
  size_t iterations;    /**< Iterations performed. */
  bool converged;       /**< Whether the tolerance was met. */
  double* draws;        /**< draw_count x dim constrained draws, row-major. */
  size_t draw_count;    /**< Number of draws. */
} datamunge_bayes_AdviResult;

/** @brief Releases a fit and zeroes it (NULL is accepted).
 *  @param r The fit. */
DATAMUNGE_C_API void datamunge_bayes_AdviResult_free(datamunge_bayes_AdviResult* r);

/** @brief Fits ADVI.
 *  @param log_density Log density (with gradient) on the constrained scale.
 *  @param initial Initial values of @p dim parameters (inside their supports).
 *  @param dim Dimension (positive).
 *  @param options Settings.
 *  @param out Receives the fit.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (empty initial value, support count, bad
 *          options, invalid support bounds, initial value outside its support, gradient of the
 *          wrong length); DATAMUNGE_RUNTIME_ERROR (every candidate step size diverged, the
 *          optimisation diverged); a callback's own failure status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_advi(datamunge_optim_DifferentiableFunction log_density,
                                                      const double* initial, size_t dim,
                                                      const datamunge_bayes_AdviOptions* options,
                                                      datamunge_bayes_AdviResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_ADVI_H */
