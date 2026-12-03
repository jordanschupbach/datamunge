/** @file cointegration.h
 *  @brief Johansen cointegration rank tests and vector error-correction models (VECM).
 *
 *  C++: datamunge/stats/cointegration.hpp wraps this API. Matrices are row-major; arrays in the
 *  result structs are library-allocated and released by the matching `_clear` function.
 */
#ifndef DATAMUNGE_STATS_COINTEGRATION_H
#define DATAMUNGE_STATS_COINTEGRATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Deterministic terms of the Johansen test, as statsmodels' `det_order`. */
typedef enum datamunge_stats_JohansenDeterministic {
  DATAMUNGE_STATS_JOHANSEN_DETERMINISTIC_NONE = 0,     /**< No deterministic terms (det_order = -1). */
  DATAMUNGE_STATS_JOHANSEN_DETERMINISTIC_CONSTANT = 1, /**< Demean levels and differences (det_order = 0). */
  DATAMUNGE_STATS_JOHANSEN_DETERMINISTIC_LINEAR = 2    /**< Remove a linear trend from levels, then demean (det_order = 1). */
} datamunge_stats_JohansenDeterministic;

/** @brief Options for datamunge_stats_johansen_test(). Any deterministic value other than NONE
 *  and CONSTANT acts as LINEAR, as in the C++ API. */
typedef struct datamunge_stats_JohansenOptions {
  datamunge_stats_JohansenDeterministic deterministic; /**< Deterministic terms (C++ default: constant). */
  size_t lagged_differences;                           /**< Lagged differences partialled out (C++ default: 1). */
} datamunge_stats_JohansenOptions;

/** @brief Result of datamunge_stats_johansen_test(); K = `variables`. */
typedef struct datamunge_stats_JohansenTest {
  size_t variables;                 /**< Number of series K. */
  double* eigenvalues;              /**< K squared canonical correlations, decreasing. */
  double* eigenvectors;             /**< K x K eigenvectors (columns), V'S_kk V = I, first nonzero entry positive. */
  double* trace;                    /**< K trace statistics for H0: rank <= r, r = 0..K-1. */
  double* max_eigenvalue;           /**< K maximum-eigenvalue statistics for H0: rank r against r + 1. */
  double* trace_critical;           /**< K x 3 Osterwald-Lenum 90/95/99% critical values (NaN beyond 12 free dimensions). */
  double* max_eigenvalue_critical;  /**< K x 3 critical values for `max_eigenvalue`. */
  size_t trace_rank;                /**< First r whose trace test is not rejected at 5% (K if all are). */
  size_t max_eigenvalue_rank;       /**< First r whose maximum-eigenvalue test is not rejected at 5%. */
  size_t observations;              /**< Effective sample size T. */
} datamunge_stats_JohansenTest;

/** @brief Releases the arrays of @p test and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_JohansenTest_clear(datamunge_stats_JohansenTest* test);

/** @brief Johansen reduced-rank tests for the number of cointegrating relations (statsmodels
 *  `coint_johansen` conventions and tables).
 *  @param y        n x K finite observations in levels.
 *  @param options  Deterministic terms and lagged differences.
 *  @param out      Result (overwritten; release with datamunge_stats_JohansenTest_clear()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("johansen_test: need at least two series",
 *          "johansen_test: observations must be finite", "johansen_test: too few observations",
 *          "cointegration: singular moment matrix (collinear data?)"); DATAMUNGE_RUNTIME_ERROR (eigensolver failed); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_johansen_test(datamunge_cmat_f64 y,
                                                              datamunge_stats_JohansenOptions options,
                                                              datamunge_stats_JohansenTest* out);

/** @brief Placement of a deterministic term in a VECM. */
typedef enum datamunge_stats_VecmTerm {
  DATAMUNGE_STATS_VECM_TERM_NONE = 0,   /**< Term absent. */
  DATAMUNGE_STATS_VECM_TERM_INSIDE = 1, /**< Restricted to the cointegrating relations ("ci" / "li"). */
  DATAMUNGE_STATS_VECM_TERM_OUTSIDE = 2 /**< Unrestricted in the short-run equations ("co" / "lo"). */
} datamunge_stats_VecmTerm;

/** @brief Options for datamunge_stats_fit_vecm(). */
typedef struct datamunge_stats_VecmOptions {
  size_t rank;                       /**< Cointegrating rank r, 1 to K - 1 (C++ default: 1). */
  size_t lagged_differences;         /**< Short-run lags k (C++ default: 1). */
  datamunge_stats_VecmTerm constant; /**< Constant placement (C++ default: outside). */
  datamunge_stats_VecmTerm trend;    /**< Linear-trend placement (C++ default: none). */
} datamunge_stats_VecmOptions;

/** @brief A fitted VECM. With K = variables, r = rank, k = lagged_differences, p = k + 1,
 *  T = observations, din / dout = number of inside / outside deterministic terms, every matrix
 *  is row-major with the shape given. Release with datamunge_stats_VecmModel_clear(). */
typedef struct datamunge_stats_VecmModel {
  size_t rank;                     /**< Cointegrating rank r. */
  size_t lagged_differences;       /**< Short-run lags k. */
  size_t variables;                /**< Number of series K. */
  size_t observations;             /**< Effective sample size T = n - k - 1. */
  datamunge_stats_VecmTerm constant; /**< Constant placement. */
  datamunge_stats_VecmTerm trend;    /**< Trend placement. */
  size_t deterministic_inside;     /**< din: restricted terms (constant, then trend, as present). */
  size_t deterministic_outside;    /**< dout: unrestricted terms (constant, then trend, as present). */
  double* alpha;                   /**< K x r adjustment coefficients. */
  double* beta;                    /**< K x r cointegrating vectors (first r rows the identity). */
  double* beta_deterministic;      /**< din x r restricted deterministic rows. */
  double* gamma;                   /**< K x Kk short-run matrices [Gamma_1, ..., Gamma_k]. */
  double* deterministic;           /**< K x dout unrestricted deterministic coefficients. */
  double* alpha_standard_errors;   /**< K x r. */
  double* beta_standard_errors;    /**< K x r (zero for the identity rows). */
  double* beta_deterministic_standard_errors; /**< din x r. */
  double* gamma_standard_errors;   /**< K x Kk. */
  double* deterministic_standard_errors; /**< K x dout. */
  double* sigma;                   /**< K x K residual covariance with divisor T. */
  double* residuals;               /**< T x K residuals. */
  double* eigenvalues;             /**< K canonical-correlation eigenvalues, decreasing. */
  double log_likelihood;           /**< Maximized Gaussian log likelihood. */
  double* var_coefficients;        /**< p consecutive K x K levels-VAR matrices A_1..A_p. */
  double* history;                 /**< p x K last observations, oldest first. */
} datamunge_stats_VecmModel;

/** @brief Releases the arrays of @p model and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_VecmModel_clear(datamunge_stats_VecmModel* model);

/** @brief Fits a VECM of given cointegrating rank by Johansen's reduced-rank maximum likelihood
 *  (statsmodels `VECM(...).fit()` conventions).
 *  @param y        n x K finite observations in levels.
 *  @param options  Rank, lags and deterministic terms.
 *  @param out      Result (overwritten; release with datamunge_stats_VecmModel_clear()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_vecm: need at least two series",
 *          "fit_vecm: observations must be finite", "fit_vecm: rank must lie in 1..K-1",
 *          "fit_vecm: too few observations", "fit_vecm: cannot normalize the cointegrating vectors",
 *          "cointegration: singular moment matrix (collinear data?)"); DATAMUNGE_RUNTIME_ERROR
 *          (eigensolver failed); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_vecm(datamunge_cmat_f64 y, datamunge_stats_VecmOptions options,
                                                         datamunge_stats_VecmModel* out);

/** @brief Borrowed views of the parts of a VECM that forecasting reads. */
typedef struct datamunge_stats_VecmForecastModel {
  size_t variables;                 /**< Number of series K. */
  size_t rank;                      /**< Cointegrating rank r. */
  size_t lagged_differences;        /**< Short-run lags k (p = k + 1). */
  size_t observations;              /**< Effective sample size T. */
  datamunge_stats_VecmTerm constant; /**< Constant placement. */
  datamunge_stats_VecmTerm trend;    /**< Trend placement. */
  datamunge_cmat_f64 alpha;              /**< At least K x r. */
  datamunge_cmat_f64 beta_deterministic; /**< At least din x r (read only for inside terms). */
  datamunge_cmat_f64 deterministic;      /**< At least K x dout (read only for outside terms). */
  datamunge_cmat_f64 history;            /**< At least p x K. */
  const datamunge_cmat_f64* var_coefficients; /**< p views, each at least K x K. */
} datamunge_stats_VecmForecastModel;

/** @brief Point forecasts from the levels-VAR representation (statsmodels `VECMResults.predict`).
 *  @param model    Model views.
 *  @param horizon  Steps ahead (positive).
 *  @param out      horizon x K output.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("forecast_vecm: horizon must be positive",
 *          "forecast_vecm: output must be horizon by K", "forecast_vecm: model matrices are smaller
 *          than its dimensions"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_forecast_vecm(const datamunge_stats_VecmForecastModel* model,
                                                              size_t horizon, datamunge_mat_f64 out);

/** @brief datamunge_stats_forecast_vecm() for a model returned by datamunge_stats_fit_vecm().
 *  @return As datamunge_stats_forecast_vecm(), plus DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_VecmModel_forecast(const datamunge_stats_VecmModel* model,
                                                                   size_t horizon, datamunge_mat_f64 out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_COINTEGRATION_H */
