/** @file panel_fixed_effects.h
 *  @brief Linear regression with absorbed unit and period fixed effects and clustered inference.
 *
 *  C API behind datamunge/stats/panel_fixed_effects.hpp (fit_two_way_fixed_effects() and
 *  PanelFixedEffectsFit::test_contrast()). Unit effects are swept out by within-unit centering;
 *  period effects by preconditioned conjugate gradients on the anchored period Schur complement
 *  (one anchored period per connected component of the unit-by-period incidence graph), without
 *  dummy columns. Slopes come from a one-sided Jacobi SVD of the absorbed design in long double,
 *  and the covariance is the one- or two-way cluster sandwich of cluster_covariance.h.
 *
 *  References: S. Gaure (2013), OLS with multiple high dimensional category variables,
 *  Computational Statistics & Data Analysis 66, 8-18; A. C. Cameron, J. B. Gelbach and D. L. Miller
 *  (2011), Robust inference with multiway clustering, JBES 29(2), 238-249.
 */
#ifndef DATAMUNGE_STATS_PANEL_FIXED_EFFECTS_H
#define DATAMUNGE_STATS_PANEL_FIXED_EFFECTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Panel dimensions forming the clustered sandwich (C++ `PanelClustering`). */
typedef enum datamunge_stats_PanelClustering {
  DATAMUNGE_STATS_PANEL_CLUSTERING_UNIT = 0,         /**< Sum scores within units. */
  DATAMUNGE_STATS_PANEL_CLUSTERING_TIME = 1,         /**< Sum scores within periods. */
  DATAMUNGE_STATS_PANEL_CLUSTERING_UNIT_AND_TIME = 2 /**< Unit plus period minus joint-cell covariance. */
} datamunge_stats_PanelClustering;

/** @brief Clustering and numerical controls (C++ `PanelFixedEffectsOptions`). */
typedef struct datamunge_stats_PanelFixedEffectsOptions {
  datamunge_stats_PanelClustering clustering; /**< Which panel dimensions are clusters. */
  int finite_sample_adjustment;               /**< Nonzero multiplies each component by G/(G-1) (n-1)/residual_df. */
  double tolerance;                           /**< Relative residual tolerance of the period solve, in (0, 1). */
  size_t max_iterations;                      /**< Iteration limit per column; 0 uses max(1000, periods). */
} datamunge_stats_PanelFixedEffectsOptions;

/** @brief Clustered Wald t test of a slope contrast (C++ `PanelContrastResult`). */
typedef struct datamunge_stats_PanelContrastResult {
  double estimate;       /**< Estimated linear combination of slopes. */
  double standard_error; /**< Cluster-robust standard error. */
  double t_statistic;    /**< (estimate - null) / standard_error. */
  size_t df;             /**< Cluster-count degrees of freedom. */
  double p_value;        /**< Two-sided p-value. */
} datamunge_stats_PanelContrastResult;

/** @brief Fitted two-way fixed-effects panel (C++ `PanelFixedEffectsFit`); arrays are owned
 *         (release with datamunge_stats_PanelFixedEffectsFit_free()). */
typedef struct datamunge_stats_PanelFixedEffectsFit {
  size_t observations;         /**< Rows n. */
  size_t slopes;               /**< Predictor columns p. */
  double* coefficients;        /**< p slopes. */
  double* covariance;          /**< p x p row-major cluster sandwich covariance. */
  double* fitted;              /**< n fitted outcomes in input order. */
  double* residuals;           /**< n residuals in input order. */
  int64_t* unit_levels;        /**< Ascending observed unit labels. */
  size_t nunits;               /**< Number of units. */
  int64_t* time_levels;        /**< Ascending observed period labels. */
  size_t nperiods;             /**< Number of periods. */
  double* unit_effects;        /**< nunits unit intercepts. */
  double* time_effects;        /**< nperiods period intercepts (first period of each component is zero). */
  size_t connected_components; /**< Components of the unit-by-period incidence graph. */
  size_t fixed_effect_rank;    /**< nunits + nperiods - connected_components. */
  size_t residual_df;          /**< n - fixed_effect_rank - p. */
  size_t cluster_df;           /**< Smallest selected marginal cluster count minus one. */
} datamunge_stats_PanelFixedEffectsFit;

/** @brief Default options: unit clustering, adjustment on, tolerance 1e-13, automatic iteration limit. */
DATAMUNGE_C_API datamunge_stats_PanelFixedEffectsOptions datamunge_stats_PanelFixedEffectsOptions_default(void);

/** @brief Releases the arrays of @p fit and zeroes it (NULL is accepted). */
DATAMUNGE_C_API void datamunge_stats_PanelFixedEffectsFit_free(datamunge_stats_PanelFixedEffectsFit* fit);

/** @brief Fits an additive unit and period fixed-effects regression with clustered covariance.
 *  @param predictors n x p row-major finite slope predictors (no intercept).
 *  @param n Rows.  @param p Predictor columns.
 *  @param response n finite outcomes.  @param unit n unit labels.  @param time n period labels.
 *  @param options Controls.  @param out Receives the fit.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("panel fixed effects: invalid data or solver controls",
 *          "...: unknown clustering option", "...: at least two clusters per dimension are required",
 *          "...: insufficient residual degrees of freedom", "...: constant slope predictor within units",
 *          "...: aliased slopes after absorption"), DATAMUNGE_LENGTH_ERROR, DATAMUNGE_RUNTIME_ERROR
 *          ("panel fixed effects: period absorption did not converge", "...: slope factorization did not
 *          converge"), DATAMUNGE_OVERFLOW ("panel fixed effects: result exceeds the finite reporting range"),
 *          the cluster covariance errors or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_two_way_fixed_effects(
    const double* predictors, size_t n, size_t p, const double* response, const int64_t* unit, const int64_t* time,
    datamunge_stats_PanelFixedEffectsOptions options, datamunge_stats_PanelFixedEffectsFit* out);

/** @brief Tests a linear combination of slopes with the clustered covariance.
 *  @param coefficients Slopes.  @param p Their count.
 *  @param covariance Row-major covariance.  @param rows Its rows.  @param cols Its columns.
 *  @param cluster_df Degrees of freedom.  @param weights Contrast weights.  @param nweights Their count.
 *  @param null_value Null value of the weighted sum.  @param out Receives the test.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("panel fixed effects: invalid contrast or fitted model"),
 *          DATAMUNGE_DOMAIN_ERROR ("panel fixed effects: contrast variance must be positive"),
 *          DATAMUNGE_OVERFLOW or the Student-t tail errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_PanelFixedEffectsFit_test_contrast(
    const double* coefficients, size_t p, const double* covariance, size_t rows, size_t cols, size_t cluster_df,
    const double* weights, size_t nweights, double null_value, datamunge_stats_PanelContrastResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_PANEL_FIXED_EFFECTS_H */
