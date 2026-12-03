/** @file arellano_bond.h
 *  @brief Difference GMM (Arellano-Bond) for dynamic panels with Windmeijer-corrected two-step
 *         covariance, Hansen overidentification and residual serial correlation tests.
 *
 *  Equations are first differences y_it - y_i,t-1 on the lagged differenced outcome, the
 *  differenced regressors and optional period effects, at consecutive periods. Lagged levels
 *  are sparse instruments (collapsed across periods by default). Arithmetic is in long double.
 *
 *  C++: datamunge/stats/arellano_bond.hpp wraps this API.
 *
 *  References: M. Arellano and S. Bond (1991), Some tests of specification for panel data,
 *  Rev. Econ. Stud. 58(2); F. Windmeijer (2005), A finite sample correction for the variance of
 *  linear efficient two-step GMM estimators, J. Econometrics 126(1).
 */
#ifndef DATAMUNGE_STATS_ARELLANO_BOND_H
#define DATAMUNGE_STATS_ARELLANO_BOND_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Regressor timing (values match the C++ enum). */
typedef enum datamunge_stats_ArellanoBondRegressor {
  DATAMUNGE_STATS_ARELLANO_BOND_STRICTLY_EXOGENOUS = 0, /**< Instrumented by its own difference. */
  DATAMUNGE_STATS_ARELLANO_BOND_PREDETERMINED = 1,      /**< Levels lagged at least one period. */
  DATAMUNGE_STATS_ARELLANO_BOND_ENDOGENOUS = 2          /**< Levels lagged at least two periods. */
} datamunge_stats_ArellanoBondRegressor;

/** @brief Weighting step (values match the C++ enum). */
typedef enum datamunge_stats_ArellanoBondStep {
  DATAMUNGE_STATS_ARELLANO_BOND_STEP_ONE = 0, /**< Spherical-error first step. */
  DATAMUNGE_STATS_ARELLANO_BOND_STEP_TWO = 1  /**< Efficient second step with Windmeijer covariance. */
} datamunge_stats_ArellanoBondStep;

/** @brief Estimator settings (see datamunge_stats_arellano_bond_defaults()). */
typedef struct datamunge_stats_ArellanoBondOptions {
  int step;                   /**< A datamunge_stats_ArellanoBondStep value (default one). */
  int collapse;               /**< Nonzero shares lag instruments across periods (default 1). */
  int time_effects;           /**< Nonzero adds differenced period effects (default 0). */
  size_t minimum_outcome_lag; /**< Earliest outcome-level lag, at least 2 (default 2). */
  size_t maximum_lag;         /**< Largest instrument lag, 0 for all (default 0). */
  size_t max_serial_order;    /**< Largest serial test lag, 0 to skip (default 2). */
  double relative_tolerance;  /**< Relative rank cutoff in (0, 1) (default 1e-10). */
  const int* regressor_types; /**< Timing per regressor (datamunge_stats_ArellanoBondRegressor), or NULL. */
  size_t regressor_type_count; /**< Entries of regressor_types (0 = all strictly exogenous). */
} datamunge_stats_ArellanoBondOptions;

/** @brief One serial correlation test. */
typedef struct datamunge_stats_ArellanoBondSerialTest {
  size_t lag;       /**< Separation in periods. */
  size_t pairs;     /**< Within-unit residual pairs. */
  double statistic; /**< Signed normal statistic. */
  double p_value;   /**< Two-sided normal p-value. */
} datamunge_stats_ArellanoBondSerialTest;

/** @brief A fit (arrays library-allocated; release with datamunge_stats_ArellanoBondFit_free()). */
typedef struct datamunge_stats_ArellanoBondFit {
  double* coefficients;       /**< Lagged outcome, regressors, then period effects (count). */
  double* covariance;         /**< count x count row-major cluster-robust covariance. */
  size_t count;               /**< Coefficients. */
  int64_t* time_levels;       /**< Period-effect labels (time_level_count). */
  size_t time_level_count;    /**< Period effects. */
  size_t* equation_rows;      /**< Original row of each equation, increasing (equation_count). */
  double* fitted;             /**< Fitted first differences (equation_count). */
  double* residuals;          /**< Residual first differences (equation_count). */
  size_t equation_count;      /**< Equations. */
  size_t units;               /**< Units with a usable equation. */
  size_t instrument_columns;  /**< Instrument columns before rank truncation. */
  size_t instrument_rank;     /**< Retained weight rank of the selected step. */
  datamunge_stats_ArellanoBondSerialTest* serial_correlation; /**< Tests in lag order (serial_count). */
  size_t serial_count;        /**< Tests reported. */
  int has_hansen;             /**< Nonzero when the Hansen fields are set. */
  double hansen_statistic;    /**< Hansen J statistic. */
  size_t hansen_df;           /**< Its degrees of freedom. */
  double hansen_p_value;      /**< Upper chi-square tail. */
} datamunge_stats_ArellanoBondFit;

/** @brief The default options. */
DATAMUNGE_C_API datamunge_stats_ArellanoBondOptions datamunge_stats_arellano_bond_defaults(void);

/** @brief Releases the arrays of @p fit (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_ArellanoBondFit_free(datamunge_stats_ArellanoBondFit* fit);

/** @brief Fits difference GMM.
 *  @param predictors n x p level regressors (p may be 0).
 *  @param response n outcomes.
 *  @param n Observations (must equal the predictor rows).
 *  @param unit Unit labels.
 *  @param unit_count Number of unit labels (must equal n).
 *  @param time Period labels.
 *  @param time_count Number of period labels (must equal n).
 *  @param options Settings.
 *  @param out Receives the fit.
 *  @return DATAMUNGE_INVALID_ARGUMENT for invalid inputs, duplicate periods or too few equations;
 *          DATAMUNGE_DOMAIN_ERROR for unidentified models; DATAMUNGE_LENGTH_ERROR for workspaces
 *          beyond storage; DATAMUNGE_RUNTIME_ERROR when a factorization fails; DATAMUNGE_OVERFLOW
 *          for results beyond double; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_arellano_bond(datamunge_cmat_f64 predictors,
                                                                   const double* response, size_t n,
                                                                   const int64_t* unit, size_t unit_count,
                                                                   const int64_t* time, size_t time_count,
                                                                   const datamunge_stats_ArellanoBondOptions* options,
                                                                   datamunge_stats_ArellanoBondFit* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ARELLANO_BOND_H */
