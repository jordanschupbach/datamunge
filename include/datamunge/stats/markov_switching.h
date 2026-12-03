/** @file markov_switching.h
 *  @brief Markov-switching (Hamilton) regression: Hamilton filter, Kim smoother, EM start,
 *         L-BFGS and safeguarded Newton refinement, numerical-Hessian standard errors.
 *
 *  y_t = x_t' beta_{s_t} + e_t, e_t ~ N(0, sigma^2_{s_t}), with s_t a k-state Markov chain
 *  started from its ergodic distribution. Parameters are reported in statsmodels order.
 *
 *  C++: datamunge/stats/markov_switching.hpp wraps this API.
 *
 *  References: J. D. Hamilton (1989), A new approach to the economic analysis of nonstationary
 *  time series and the business cycle, Econometrica 57(2); C.-J. Kim (1994), Dynamic linear
 *  models with Markov-switching, Journal of Econometrics 60.
 */
#ifndef DATAMUNGE_STATS_MARKOV_SWITCHING_H
#define DATAMUNGE_STATS_MARKOV_SWITCHING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Fit options (C++ defaults: 2 regimes, intercept, switching variance, 500 EM
 *         iterations, 2000 L-BFGS iterations). */
typedef struct datamunge_stats_MarkovSwitchingOptions {
  size_t regimes;          /**< Number of regimes k (at least 2). */
  bool intercept;          /**< Prepend a switching constant. */
  bool switching_variance; /**< Regime-specific variances (otherwise one shared variance). */
  size_t em_iterations;    /**< EM iterations before quasi-Newton refinement. */
  size_t max_iterations;   /**< L-BFGS iteration limit. */
} datamunge_stats_MarkovSwitchingOptions;

/** @brief Library-owned fit; release with datamunge_stats_MarkovSwitchingFit_clear(). */
typedef struct datamunge_stats_MarkovSwitchingFit {
  size_t n;                       /**< Observations. */
  size_t regimes;                 /**< k. */
  size_t regressors;              /**< p (including the constant). */
  double* transition;             /**< k x k row-major, (i, j) = P(s_t = j | s_{t-1} = i). */
  double* coefficients;           /**< k x p row-major (constant first). */
  double* variances;              /**< k variances. */
  double* steady_state;           /**< k ergodic probabilities. */
  double* expected_durations;     /**< k values 1 / (1 - p_ss). */
  double* parameters;             /**< Natural parameters in statsmodels order. */
  double* standard_errors;        /**< Their standard errors (NaN when unavailable). */
  size_t parameter_count;         /**< Length of the two arrays above. */
  double log_likelihood;          /**< Maximized log likelihood. */
  double aic;                     /**< -2 l + 2 q. */
  double bic;                     /**< -2 l + q log n. */
  double* filtered_probabilities; /**< n x k row-major P(s_t | y_{1:t}). */
  double* smoothed_probabilities; /**< n x k row-major P(s_t | y_{1:n}). */
  bool converged;                 /**< Whether the final gradient was small. */
} datamunge_stats_MarkovSwitchingFit;

/** @brief Releases a fit and zeroes it (NULL is accepted).  @param fit The fit. */
DATAMUNGE_C_API void datamunge_stats_MarkovSwitchingFit_clear(datamunge_stats_MarkovSwitchingFit* fit);

/** @brief Fits a Markov-switching regression.
 *  @param y Response.  @param n Its length.  @param x n x m regressors (m may be 0 with an
 *         intercept).  @param options Options.  @param out Receives the fit (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_markov_switching: need at least two
 *          regimes", "...: x must have one row per observation", "...: need a constant or at
 *          least one regressor", "...: too few observations for the parameters", "...: y must
 *          be finite", "...: x must be finite", "...: the regression fits exactly");
 *          DATAMUNGE_RUNTIME_ERROR (singular systems from LU); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_markov_switching(
    const double* y, size_t n, datamunge_cmat_f64 x, const datamunge_stats_MarkovSwitchingOptions* options,
    datamunge_stats_MarkovSwitchingFit* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MARKOV_SWITCHING_H */
