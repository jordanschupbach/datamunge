/** @file unit_root.h
 *  @brief Unit-root and stationarity tests: augmented Dickey-Fuller, Phillips-Perron and KPSS,
 *         with MacKinnon p-values and critical values.
 *
 *  Regressions are solved through the symmetric eigendecomposition of the Gram matrix
 *  (datamunge_linalg_symmetric_eigen_f64). Messages match the C++ API.
 *
 *  C++: datamunge/stats/unit_root.hpp wraps this API.
 *
 *  References: J. G. MacKinnon (1994), Approximate asymptotic distribution functions for
 *  unit-root and cointegration tests, JBES 12(2); J. G. MacKinnon (2010), Critical values for
 *  cointegration tests, Queen's Economics Department WP 1227; P. C. B. Phillips and P. Perron
 *  (1988), Biometrika 75(2); D. Kwiatkowski, P. C. B. Phillips, P. Schmidt and Y. Shin (1992),
 *  Journal of Econometrics 54; B. Hobijn, P. H. Franses and M. Ooms (1998).
 */
#ifndef DATAMUNGE_STATS_UNIT_ROOT_H
#define DATAMUNGE_STATS_UNIT_ROOT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Deterministic terms of the test regression (same order as UnitRootTrend). */
typedef enum datamunge_stats_UnitRootTrend {
  DATAMUNGE_STATS_UNIT_ROOT_TREND_NONE,     /**< No deterministic terms. */
  DATAMUNGE_STATS_UNIT_ROOT_TREND_CONSTANT, /**< Intercept. */
  DATAMUNGE_STATS_UNIT_ROOT_TREND_LINEAR    /**< Intercept and linear trend. */
} datamunge_stats_UnitRootTrend;

/** @brief ADF lag rule (same order as LagSelection). */
typedef enum datamunge_stats_LagSelection {
  DATAMUNGE_STATS_LAG_SELECTION_FIXED, /**< Exactly the given number of lags. */
  DATAMUNGE_STATS_LAG_SELECTION_AIC,   /**< Minimize AIC over 0..max lags. */
  DATAMUNGE_STATS_LAG_SELECTION_BIC    /**< Minimize BIC over 0..max lags. */
} datamunge_stats_LagSelection;

/** @brief Dickey-Fuller critical values. */
typedef struct datamunge_stats_UnitRootCriticalValues {
  double one_percent;  /**< 1% critical value. */
  double five_percent; /**< 5% critical value. */
  double ten_percent;  /**< 10% critical value. */
} datamunge_stats_UnitRootCriticalValues;

/** @brief Result of an ADF or Phillips-Perron test. */
typedef struct datamunge_stats_UnitRootTest {
  double statistic;                                /**< ADF t, or Phillips-Perron Z_tau. */
  double p_value;                                  /**< MacKinnon (1994) p-value. */
  double z_alpha;                                  /**< Phillips-Perron Z_alpha (NaN for ADF). */
  double coefficient;                              /**< Estimated rho - 1. */
  size_t lags;                                     /**< Lags used. */
  size_t observations;                             /**< Observations in the regression. */
  datamunge_stats_UnitRootCriticalValues critical; /**< Critical values. */
} datamunge_stats_UnitRootTest;

/** @brief ADF options (C++ defaults: constant, aic, no lags). */
typedef struct datamunge_stats_AdfOptions {
  datamunge_stats_UnitRootTrend trend;    /**< Deterministic terms. */
  datamunge_stats_LagSelection selection; /**< Lag rule. */
  bool has_lags;                          /**< Whether @p lags is set. */
  size_t lags;                            /**< Fixed or maximum lag (Schwert rule when unset). */
} datamunge_stats_AdfOptions;

/** @brief Phillips-Perron options (C++ defaults: constant, no lags). */
typedef struct datamunge_stats_PhillipsPerronOptions {
  datamunge_stats_UnitRootTrend trend; /**< Deterministic terms. */
  bool has_lags;                       /**< Whether @p lags is set. */
  size_t lags;                         /**< Newey-West lags (floor(4 (n/100)^(1/4)) when unset). */
} datamunge_stats_PhillipsPerronOptions;

/** @brief KPSS options (C++ defaults: constant, no lags). */
typedef struct datamunge_stats_KpssOptions {
  datamunge_stats_UnitRootTrend trend; /**< Constant or linear. */
  bool has_lags;                       /**< Whether @p lags is set. */
  size_t lags;                         /**< Bartlett lags (automatic bandwidth when unset). */
} datamunge_stats_KpssOptions;

/** @brief KPSS critical values. */
typedef struct datamunge_stats_KpssCriticalValues {
  double ten_percent;            /**< 10%. */
  double five_percent;           /**< 5%. */
  double two_and_a_half_percent; /**< 2.5%. */
  double one_percent;            /**< 1%. */
} datamunge_stats_KpssCriticalValues;

/** @brief Result of a KPSS test. */
typedef struct datamunge_stats_KpssTest {
  double statistic;                            /**< The eta statistic. */
  double p_value;                              /**< Interpolated p-value in [0.01, 0.10]. */
  bool p_value_truncated;                      /**< Whether the p-value is a table bound. */
  size_t lags;                                 /**< Bartlett lags used. */
  datamunge_stats_KpssCriticalValues critical; /**< Critical values. */
} datamunge_stats_KpssTest;

/** @brief Augmented Dickey-Fuller test.
 *  @param y Series.  @param n Its length.  @param options Options.  @param out Receives the test.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("unit root test: need at least four finite
 *          observations", "augmented_dickey_fuller: series too short for the lags", "unit root
 *          test: too few observations for the regression", "unit root test: singular regression
 *          (constant series?)", "unit root test: invalid trend"); DATAMUNGE_RUNTIME_ERROR
 *          (eigensolver); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_augmented_dickey_fuller(const double* y, size_t n,
                                                                         const datamunge_stats_AdfOptions* options,
                                                                         datamunge_stats_UnitRootTest* out);

/** @brief Phillips-Perron test.
 *  @param y Series.  @param n Its length.  @param options Options.  @param out Receives the test.
 *  @return As the ADF test, plus DATAMUNGE_INVALID_ARGUMENT ("phillips_perron: more Newey-West
 *          lags than observations"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_phillips_perron(const double* y, size_t n,
                                                                 const datamunge_stats_PhillipsPerronOptions* options,
                                                                 datamunge_stats_UnitRootTest* out);

/** @brief MacKinnon (1994) approximate p-value of a Dickey-Fuller statistic.
 *  @param tau Statistic.  @param trend Deterministic terms.
 *  @return The p-value (NaN for NaN @p tau or an invalid @p trend). */
DATAMUNGE_C_API double datamunge_stats_unit_root_p_value(double tau, datamunge_stats_UnitRootTrend trend);

/** @brief MacKinnon (2010) finite-sample critical values.
 *  @param trend Deterministic terms.  @param observations Sample size.  @param out Receives them.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("unit_root_critical_values: need a positive
 *          sample size", "unit root test: invalid trend"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_unit_root_critical_values(datamunge_stats_UnitRootTrend trend,
                                                                           size_t observations,
                                                                           datamunge_stats_UnitRootCriticalValues* out);

/** @brief KPSS stationarity test.
 *  @param y Series.  @param n Its length.  @param options Options.  @param out Receives the test.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("unit root test: need at least four finite
 *          observations", "kpss_test: trend must be constant or linear", "kpss_test: residuals
 *          are identically zero", regression errors as the ADF test); DATAMUNGE_RUNTIME_ERROR;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kpss_test(const double* y, size_t n,
                                                           const datamunge_stats_KpssOptions* options,
                                                           datamunge_stats_KpssTest* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_UNIT_ROOT_H */
