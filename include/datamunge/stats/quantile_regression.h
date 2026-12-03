/** @file quantile_regression.h
 *  @brief Linear quantile regression on a numeric design: exact simplex (vertex descent with
 *         the dual solution) and scaled ADMM solvers, the check loss, Hall-Sheather and
 *         Bofinger bandwidths, and IID / NID / bootstrap standard errors.
 *
 *  The C API works on a design that is already built (X n x p, y, case weights). Formula
 *  resolution, the weights column and the quantile process over a DataFrame stay in the C++
 *  wrapper. Dense algebra uses the C kernels (dense_matrix.h, decompositions.h), so results
 *  match the former C++ implementation bit for bit.
 *
 *  C++: datamunge/stats/quantile_regression.hpp (QuantileRegression, check_loss,
 *  hall_sheather_bandwidth, bofinger_bandwidth, quantile_process) wraps this API.
 */
#ifndef DATAMUNGE_STATS_QUANTILE_REGRESSION_H
#define DATAMUNGE_STATS_QUANTILE_REGRESSION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Solver (C++ QuantileRegressionMethod). */
typedef enum datamunge_stats_QuantileRegressionMethod {
  DATAMUNGE_STATS_QUANTILE_REGRESSION_SIMPLEX = 0, /**< Exact vertex descent (default). */
  DATAMUNGE_STATS_QUANTILE_REGRESSION_ADMM = 1     /**< Scaled ADMM. */
} datamunge_stats_QuantileRegressionMethod;

/** @brief Standard-error method (C++ QuantileStandardErrors). */
typedef enum datamunge_stats_QuantileStandardErrors {
  DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_IID = 0,      /**< Sparsity from the residuals (iid errors). */
  DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_NID = 1,      /**< Hendricks-Koenker sandwich (default). */
  DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_BOOTSTRAP = 2 /**< Pairs bootstrap. */
} datamunge_stats_QuantileStandardErrors;

/** @brief Fitting options (C++ QuantileRegressionOptions without the weights column). */
typedef struct datamunge_stats_QuantileRegressionOptions {
  double quantile;           /**< tau in (0, 1); default 0.5. */
  double rho;                /**< ADMM penalty, > 0; default 1. */
  size_t max_iterations;     /**< ADMM iterations or simplex pivots, > 0; default 10000. */
  double absolute_tolerance; /**< ADMM absolute tolerance, > 0; default 1e-6. */
  double relative_tolerance; /**< ADMM relative tolerance, > 0; default 1e-5. */
  int adaptive_rho;          /**< Nonzero: ADMM residual balancing every 10 iterations; default 0. */
  int method;                /**< A datamunge_stats_QuantileRegressionMethod; default simplex. */
} datamunge_stats_QuantileRegressionOptions;

/** @brief The C++ defaults of datamunge_stats_QuantileRegressionOptions. */
DATAMUNGE_C_API datamunge_stats_QuantileRegressionOptions datamunge_stats_QuantileRegressionOptions_default(void);

/** @brief Checks the options in the C++ constructor's order.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("QuantileRegression: quantile must be
 *          strictly between 0 and 1", "QuantileRegression: rho must be strictly positive",
 *          "QuantileRegression: max_iterations must be positive", "QuantileRegression: tolerances
 *          must be strictly positive"). */
DATAMUNGE_C_API datamunge_status
datamunge_stats_QuantileRegressionOptions_validate(const datamunge_stats_QuantileRegressionOptions* options);

/** @brief The check loss rho_tau(r): tau r for r >= 0, (tau - 1) r otherwise. */
DATAMUNGE_C_API double datamunge_stats_check_loss(double residual, double tau);

/** @brief Hall-Sheather bandwidth n^(-1/3) z_{1-alpha/2}^(2/3) (1.5 phi(z_tau)^2 / (2 z_tau^2 + 1))^(1/3).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("hall_sheather_bandwidth: need 0 < tau < 1,
 *          n > 0, 0 < alpha < 1"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_hall_sheather_bandwidth(double tau, size_t n, double alpha,
                                                                         double* out);

/** @brief Bofinger bandwidth n^(-1/5) (4.5 phi(z_tau)^4 / (2 z_tau^2 + 1)^2)^(1/5).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("bofinger_bandwidth: need 0 < tau < 1 and
 *          n > 0"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_bofinger_bandwidth(double tau, size_t n, double* out);

/** @brief A fit. The double arrays share one block owned by @c coefficients and @c basis is a
 *         separate block; release both with datamunge_stats_QuantileRegressionFit_free(). */
typedef struct datamunge_stats_QuantileRegressionFit {
  size_t n;                    /**< Rows. */
  size_t p;                    /**< Coefficients. */
  double* coefficients;        /**< p estimates. */
  double* fitted;              /**< n fitted values (simplex: basis rows interpolate y exactly). */
  double* residuals;           /**< n residuals (simplex: exactly 0 on basis rows). */
  double* dual;                /**< n dual values (simplex: the exact LP dual; ADMM: rho u / w). */
  size_t* basis;               /**< Interpolated rows, ascending. */
  size_t basis_size;           /**< Their number. */
  double objective;            /**< Weighted check loss at the estimate. */
  double pseudo_r_squared;     /**< Koenker-Machado R1 against the weighted tau-quantile. */
  size_t iterations;           /**< ADMM iterations or simplex pivots. */
  int converged;               /**< Nonzero when the stopping rule (or optimality check) held. */
  double primal_residual_norm; /**< ADMM primal residual norm (0 for simplex). */
  double dual_residual_norm;   /**< ADMM dual residual norm (0 for simplex). */
} datamunge_stats_QuantileRegressionFit;

/** @brief Releases the arrays of @p fit (NULL is allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_QuantileRegressionFit_free(datamunge_stats_QuantileRegressionFit* fit);

/** @brief Fits the tau-quantile regression of @p y on @p x.
 *  @param options Options (validated as datamunge_stats_QuantileRegressionOptions_validate()).
 *  @param x Design, n x p.  @param y n responses.  @param weights n positive finite case weights,
 *         or NULL for all ones.
 *  @param out Receives the fit (release with datamunge_stats_QuantileRegressionFit_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (option errors, "QuantileRegression: the
 *          resolved design matrix is empty", "QuantileRegression: require at least as many
 *          observations as coefficients", "QuantileRegression: weights must be finite and strictly
 *          positive"); DATAMUNGE_RUNTIME_ERROR ("QuantileRegression: design matrix is
 *          rank-deficient", "QuantileRegression: singular simplex basis"); DATAMUNGE_LENGTH_ERROR;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_quantile_regression_fit(
    const datamunge_stats_QuantileRegressionOptions* options, datamunge_cmat_f64 x, const double* y,
    const double* weights, datamunge_stats_QuantileRegressionFit* out);

/** @brief Inference for the coefficients (C++ QuantileCoefficientTable without names/estimates).
 *  The five arrays share one block owned by @c std_error; release with
 *  datamunge_stats_QuantileCoefficientTable_free(). */
typedef struct datamunge_stats_QuantileCoefficientTable {
  size_t p;                  /**< Coefficients. */
  double* std_error;         /**< p standard errors. */
  double* t_value;           /**< p estimate / standard error. */
  double* p_value;           /**< p two-sided Student-t p-values on n - p df. */
  double* lower;             /**< p lower confidence limits. */
  double* upper;             /**< p upper confidence limits. */
  int method;                /**< The datamunge_stats_QuantileStandardErrors used. */
  double level;              /**< Confidence level. */
  double bandwidth;          /**< Hall-Sheather bandwidth (IID/NID; 0 for the bootstrap). */
  size_t replications;       /**< Bootstrap replications (0 otherwise). */
  size_t degrees_of_freedom; /**< n - p. */
} datamunge_stats_QuantileCoefficientTable;

/** @brief Releases the arrays of @p table (NULL is allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_QuantileCoefficientTable_free(datamunge_stats_QuantileCoefficientTable* table);

/** @brief Standard errors, t statistics, p-values and confidence limits of a fit.
 *  @param options The fit's options (quantile, method and solver settings for refits).
 *  @param x Design, n x p.  @param y Responses.  @param weights Case weights (NULL for ones).
 *  @param coefficients The fit's p coefficients.  @param residuals The fit's n residuals.
 *  @param method A datamunge_stats_QuantileStandardErrors (any other value means NID, as the C++
 *         else-branch did).  @param level Confidence level in (0, 1).
 *  @param replications Bootstrap replications (>= 2 for the bootstrap).
 *  @param seed SplitMix64 seed of the bootstrap resampling.  @param out Receives the table.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("QuantileRegression::coefficient_table: level
 *          must be in (0, 1)", "...: need more rows than coefficients", "...: need at least 2
 *          replications", "...: too few rows for the IID sparsity"); DATAMUNGE_RUNTIME_ERROR ("QuantileRegression::coefficient_table: too many
 *          rank-deficient resamples", "QuantileRegression: singular information matrix", solver
 *          failures); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_quantile_regression_coefficient_table(
    const datamunge_stats_QuantileRegressionOptions* options, datamunge_cmat_f64 x, const double* y,
    const double* weights, const double* coefficients, const double* residuals, int method, double level,
    size_t replications, uint64_t seed, datamunge_stats_QuantileCoefficientTable* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_QUANTILE_REGRESSION_H */
