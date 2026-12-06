/** @file var.h
 *  @brief Least-squares VAR models, Granger tests, forecasts and impulse responses.
 *  C++: datamunge/stats/var.hpp.
 */
#ifndef DATAMUNGE_STATS_VAR_H
#define DATAMUNGE_STATS_VAR_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Deterministic terms fitted alongside the lags. */
typedef enum datamunge_stats_VarTrend {
  DATAMUNGE_STATS_VAR_NONE,     /**< No deterministic terms. */
  DATAMUNGE_STATS_VAR_CONSTANT, /**< An intercept per equation. */
  DATAMUNGE_STATS_VAR_LINEAR    /**< Intercepts and a trend starting at one. */
} datamunge_stats_VarTrend;

/** @brief Lag order and deterministic terms used by fit_var. */
typedef struct datamunge_stats_VarOptions {
  size_t lags;                   /**< Nonnegative lag order. */
  datamunge_stats_VarTrend trend; /**< Deterministic terms. */
} datamunge_stats_VarOptions;

/** @brief Borrowed model inputs for diagnostics, including caller-assembled models.
 *  Row and column strides may be negative. Supply the matrices used by the
 *  requested operation. Borrowed storage remains the caller's responsibility.
 */
typedef struct datamunge_stats_VarModelView {
  size_t lags;                             /**< Fitted lag order. */
  size_t variables;                        /**< Number of time series. */
  size_t observations;                     /**< Number of estimation rows. */
  datamunge_stats_VarTrend trend;          /**< Deterministic terms. */
  datamunge_cmat_f64 parameters;           /**< Regressors by equations, deterministic rows first. */
  datamunge_cmat_f64 design_inverse;       /**< Inverse design Gram matrix. */
  datamunge_cmat_f64 sigma;                /**< Residual covariance corrected for degrees of freedom. */
  datamunge_cmat_f64 history;              /**< Last lags rows, oldest first. */
  const datamunge_cmat_f64* lag_matrices;   /**< Lag matrices in lag order, effects by equation. */
  size_t lag_count;                       /**< Number of supplied lag matrices. */
} datamunge_stats_VarModelView;

/** @brief Owned least-squares VAR fit and stability diagnostics. */
typedef struct datamunge_stats_VarModel {
  datamunge_stats_VarModelView view;        /**< Borrows storage owned by this fit. */
  datamunge_cmat_f64 standard_errors;      /**< Standard errors in parameter layout. */
  datamunge_cmat_f64 sigma_mle;             /**< Residual covariance with divisor observations. */
  datamunge_cmat_f64 residuals;            /**< Estimation rows by equations. */
  double log_likelihood;                   /**< Conditional Gaussian log likelihood. */
  double aic;                              /**< Akaike information criterion. */
  double bic;                              /**< Schwarz information criterion. */
  double hqic;                             /**< Hannan–Quinn information criterion. */
  double fpe;                              /**< Final prediction error. */
  datamunge_cvec_f64 companion_moduli;     /**< Eigenvalue moduli, largest first. */
  bool stable;                             /**< True when all moduli are strictly below one. */
} datamunge_stats_VarModel;

/** @brief Releases an owned fit and resets it to zero.
 *  @param model A fit or zero-initialized result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_VarModel model = {0};
 *  datamunge_stats_VarModel_clear(&model);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_VarModel_clear(datamunge_stats_VarModel* model);

/** @brief Fits a VAR by least squares and assesses stability.
 *  @param y Finite observations ordered in time, one column per variable.
 *  @param options Lag order and deterministic terms.
 *  @param out Receives an owned fit or zero on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY,
 *          DATAMUNGE_LENGTH_ERROR or a decomposition error.
 *  @par Example
 *  @code
 *  const double y[] = {1, 2, 2, 4, 2, 3};
 *  datamunge_stats_VarModel fit = {0};
 *  datamunge_stats_fit_var(datamunge_cmat_f64_of(y, 6, 1),
 *      (datamunge_stats_VarOptions){1, DATAMUNGE_STATS_VAR_CONSTANT}, &fit);
 *  datamunge_stats_VarModel_clear(&fit);
 *  @endcode
 *  @par References
 *  H. Lütkepohl (2005), New Introduction to Multiple Time Series Analysis.
 *  https://doi.org/10.1007/978-3-540-27752-1
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_var(datamunge_cmat_f64 y, datamunge_stats_VarOptions options,
    datamunge_stats_VarModel* out);

/** @brief Owned information criteria evaluated on a shared estimation sample. */
typedef struct datamunge_stats_VarOrderSelection {
  size_t count;       /**< Number of orders evaluated, starting at zero. */
  double* aic;        /**< Akaike criteria by order. */
  double* bic;        /**< Schwarz criteria by order. */
  double* hqic;       /**< Hannan–Quinn criteria by order. */
  double* fpe;        /**< Final prediction errors by order. */
  size_t aic_order;   /**< Lowest order minimizing AIC. */
  size_t bic_order;   /**< Lowest order minimizing BIC. */
  size_t hqic_order;  /**< Lowest order minimizing HQIC. */
  size_t fpe_order;   /**< Lowest order minimizing FPE. */
} datamunge_stats_VarOrderSelection;

/** @brief Releases order criteria and resets the result.
 *  @param result Library-created or zero-initialized result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_VarOrderSelection result = {0};
 *  datamunge_stats_VarOrderSelection_clear(&result);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_VarOrderSelection_clear(datamunge_stats_VarOrderSelection* result);

/** @brief Evaluates all orders from zero through max_lags on the same response rows.
 *  @param y Finite observations ordered in time.
 *  @param max_lags Largest order considered and number of presample rows.
 *  @param trend Deterministic terms.
 *  @param out Receives owned criteria or zero on failure. Clear previous ownership first.
 *  @return A fitting status, or DATAMUNGE_INVALID_ARGUMENT for an insufficient sample.
 *  @par Example
 *  @code
 *  const double y[] = {1, 2, 2, 4, 2, 3};
 *  datamunge_stats_VarOrderSelection result = {0};
 *  datamunge_stats_select_var_order(datamunge_cmat_f64_of(y, 6, 1), 1, DATAMUNGE_STATS_VAR_CONSTANT, &result);
 *  datamunge_stats_VarOrderSelection_clear(&result);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_select_var_order(datamunge_cmat_f64 y, size_t max_lags,
    datamunge_stats_VarTrend trend, datamunge_stats_VarOrderSelection* out);

/** @brief Reference distribution for a Granger joint restriction test. */
typedef enum datamunge_stats_GrangerStatistic {
  DATAMUNGE_STATS_GRANGER_F,   /**< F statistic with residual denominator degrees of freedom. */
  DATAMUNGE_STATS_GRANGER_WALD /**< Wald statistic with a chi-squared reference. */
} datamunge_stats_GrangerStatistic;

/** @brief Statistic and upper-tail probability for omitted lag coefficients. */
typedef struct datamunge_stats_GrangerTest {
  double statistic;       /**< F or Wald statistic. */
  double p_value;         /**< Upper-tail probability. */
  size_t restrictions;    /**< Number of coefficients restricted to zero. */
  double denominator_df;  /**< F denominator degrees of freedom, or zero for Wald. */
} datamunge_stats_GrangerTest;

/** @brief Tests whether included lags of causing improve equations for caused.
 *  @param model Borrowed parameters, inverse Gram matrix and residual covariance.
 *  @param caused Distinct equation indices.
 *  @param causing Distinct lagged variables, disjoint from caused.
 *  @param kind Reference distribution.
 *  @param out Receives the test or zero on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OUT_OF_RANGE,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or a decomposition error.
 *  @par Example
 *  @code
 *  const double y[] = {1,2, 2,1, 2,3, 4,2, 2,5, 3,2, 0,2, 1,3};
 *  datamunge_stats_VarModel fit = {0};
 *  if (datamunge_stats_fit_var(datamunge_cmat_f64_of(y, 8, 2),
 *      (datamunge_stats_VarOptions){1, DATAMUNGE_STATS_VAR_CONSTANT}, &fit) == DATAMUNGE_OK) {
 *    const size_t caused[] = {1}, causing[] = {0};
 *    datamunge_stats_GrangerTest result;
 *    datamunge_stats_granger_causality(&fit.view, datamunge_cvec_sz_of(caused, 1),
 *        datamunge_cvec_sz_of(causing, 1), DATAMUNGE_STATS_GRANGER_F, &result);
 *  }
 *  datamunge_stats_VarModel_clear(&fit);
 *  @endcode
 *  @par References
 *  C. W. J. Granger (1969), Investigating Causal Relations by Econometric Models and Cross-Spectral Methods.
 *  https://doi.org/10.2307/1912791
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_granger_causality(const datamunge_stats_VarModelView* model,
    datamunge_cvec_sz caused, datamunge_cvec_sz causing, datamunge_stats_GrangerStatistic kind,
    datamunge_stats_GrangerTest* out);

/** @brief Owned series of square, contiguous row-major matrices. */
typedef struct datamunge_stats_VarMatrices {
  size_t count;  /**< Number of matrices. */
  size_t order;  /**< Width and height of one matrix. */
  double* data;  /**< Matrices packed in horizon order. */
} datamunge_stats_VarMatrices;

/** @brief Releases a matrix sequence and resets it.
 *  @param matrices Library-created or zero-initialized sequence, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_VarMatrices matrices = {0};
 *  datamunge_stats_VarMatrices_clear(&matrices);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_VarMatrices_clear(datamunge_stats_VarMatrices* matrices);

/** @brief Owned point forecasts and innovation-only forecast-error covariance. */
typedef struct datamunge_stats_VarForecast {
  datamunge_cmat_f64 mean;                /**< Horizon by variables mean forecast. */
  datamunge_stats_VarMatrices covariance; /**< Covariance at steps one through horizon. */
} datamunge_stats_VarForecast;

/** @brief Releases a forecast and resets it.
 *  @param forecast Library-created or zero-initialized result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_VarForecast forecast = {0};
 *  datamunge_stats_VarForecast_clear(&forecast);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_VarForecast_clear(datamunge_stats_VarForecast* forecast);

/** @brief Forecasts forward from the last presample rows.
 *  @param model Borrowed parameters, lag matrices, history and residual covariance.
 *  @param horizon Positive number of steps to forecast.
 *  @param out Receives owned forecasts or zero on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OUT_OF_RANGE,
 *          DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double covariance[] = {1};
 *  const datamunge_stats_VarModelView model = {.variables = 1, .sigma = datamunge_cmat_f64_of(covariance, 1, 1)};
 *  datamunge_stats_VarForecast forecast = {0};
 *  datamunge_stats_forecast_var(&model, 2, &forecast);
 *  datamunge_stats_VarForecast_clear(&forecast);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_forecast_var(const datamunge_stats_VarModelView* model,
    size_t horizon, datamunge_stats_VarForecast* out);

/** @brief Impulse shock type and Monte Carlo band settings. */
typedef struct datamunge_stats_VarIrfOptions {
  bool orthogonalized; /**< True for Cholesky shocks, false for reduced-form unit shocks. */
  size_t draws;        /**< Number of coefficient draws, or zero for no bands. */
  double coverage;     /**< Pointwise coverage, strictly between zero and one. */
  uint64_t seed;       /**< SplitMix64 seed. */
} datamunge_stats_VarIrfOptions;

/** @brief Owned impulse matrices and optional pointwise simulation bands. */
typedef struct datamunge_stats_VarImpulseResponse {
  datamunge_stats_VarMatrices responses; /**< Impulse responses at steps zero through horizon. */
  datamunge_stats_VarMatrices lower;     /**< Lower band, or empty when draws is zero. */
  datamunge_stats_VarMatrices upper;     /**< Upper band, or empty when draws is zero. */
  bool orthogonalized;                   /**< Whether shocks were orthogonalized. */
  double coverage;                       /**< Requested coverage. */
} datamunge_stats_VarImpulseResponse;

/** @brief Releases impulse responses and bands and resets the result.
 *  @param response Library-created or zero-initialized result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_VarImpulseResponse response = {0};
 *  datamunge_stats_VarImpulseResponse_clear(&response);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_VarImpulseResponse_clear(datamunge_stats_VarImpulseResponse* response);

/** @brief Computes VAR impulse responses with optional seeded coefficient simulation.
 *  @param model Borrowed lag matrices and residual covariance, plus parameters and inverse design for bands.
 *  @param horizon Positive largest step, including impact at zero.
 *  @param options Shock and pointwise band settings.
 *  @param out Receives owned responses or zero on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OUT_OF_RANGE,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or a factorization error.
 *  @par Example
 *  @code
 *  const double covariance[] = {1};
 *  const datamunge_stats_VarModelView model = {.variables = 1, .sigma = datamunge_cmat_f64_of(covariance, 1, 1)};
 *  datamunge_stats_VarImpulseResponse impulse = {0};
 *  datamunge_stats_var_impulse_response(&model, 2, (datamunge_stats_VarIrfOptions){true, 0, .95, 1}, &impulse);
 *  datamunge_stats_VarImpulseResponse_clear(&impulse);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_var_impulse_response(const datamunge_stats_VarModelView* model,
    size_t horizon, datamunge_stats_VarIrfOptions options, datamunge_stats_VarImpulseResponse* out);

/** @brief Computes the share of each series' forecast variance due to each orthogonal shock.
 *  @param model Borrowed lag matrices and residual covariance.
 *  @param horizon Positive number of horizons.
 *  @param out Receives owned share matrices or zero on failure. Clear previous ownership first.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OUT_OF_RANGE,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or a factorization error.
 *  @par Example
 *  @code
 *  const double covariance[] = {1};
 *  const datamunge_stats_VarModelView model = {.variables = 1, .sigma = datamunge_cmat_f64_of(covariance, 1, 1)};
 *  datamunge_stats_VarMatrices shares = {0};
 *  datamunge_stats_var_variance_decomposition(&model, 2, &shares);
 *  datamunge_stats_VarMatrices_clear(&shares);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_var_variance_decomposition(const datamunge_stats_VarModelView* model,
    size_t horizon, datamunge_stats_VarMatrices* out);

DATAMUNGE_C_END
#endif
