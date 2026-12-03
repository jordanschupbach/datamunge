/** @file lm_covariance.h
 *  @brief Heteroscedasticity-consistent (HC0-HC3), Newey-West and multiway cluster-robust
 *         sandwich covariances of a fitted linear model.
 *
 *  Backs LM::heteroscedastic_covariance(), LM::newey_west_covariance() and
 *  LM::cluster_robust_covariance() of datamunge/stats/lm.hpp (implemented in
 *  src/datamunge/stats/lm_covariance.cpp). The model is described by its weighted fit design
 *  (datamunge_stats_LmDesign of lm.h, n rows and p = rank columns), its (X'WX)^-1, its unweighted
 *  residuals and optional case weights. Sums of cross-products are accumulated in long double
 *  and symmetrized by midpoint.
 *
 *  References: H. White (1980), Econometrica 48(4), 817-838; J. G. MacKinnon and H. White (1985),
 *  Journal of Econometrics 29(3), 305-325; W. K. Newey and K. D. West (1987), Econometrica 55(3),
 *  703-708.
 */
#ifndef DATAMUNGE_STATS_LM_COVARIANCE_H
#define DATAMUNGE_STATS_LM_COVARIANCE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/cluster_covariance.h>
#include <datamunge/stats/lm.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Residual scaling of heteroscedasticity-consistent covariance (C++ `HcCovariance`). */
typedef enum datamunge_stats_HcCovariance {
  DATAMUNGE_STATS_HC_COVARIANCE_HC0 = 0, /**< Squared residuals, no correction. */
  DATAMUNGE_STATS_HC_COVARIANCE_HC1 = 1, /**< HC0 times n / (n - p). */
  DATAMUNGE_STATS_HC_COVARIANCE_HC2 = 2, /**< Squared residuals divided by one minus leverage. */
  DATAMUNGE_STATS_HC_COVARIANCE_HC3 = 3  /**< Squared residuals divided by the square of one minus leverage. */
} datamunge_stats_HcCovariance;

/** @brief Coefficient-space scores (X'WX)^-1 x_i e_i sqrt(w_i), scaled for HC2/HC3 by the leverage.
 *  @param design Weighted fit design (n x p, dense or CSR).
 *  @param xtx_inverse p x p row-major (X'WX)^-1.
 *  @param residuals n unweighted residuals.
 *  @param weights n case weights, or NULL for OLS.
 *  @param estimator HC2 or HC3 scale by sqrt(1 - h) or (1 - h); HC0 and HC1 give raw scores.
 *  @param scores Receives n x p row-major scores (caller buffer).
 *  @return DATAMUNGE_OK or DATAMUNGE_DOMAIN_ERROR ("LM covariance: leverage equals one to working
 *          precision") for HC2/HC3. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_sandwich_scores(const datamunge_stats_LmDesign* design,
                                                                   const double* xtx_inverse, const double* residuals,
                                                                   const double* weights,
                                                                   datamunge_stats_HcCovariance estimator,
                                                                   long double* scores);

/** @brief Heteroscedasticity-consistent covariance sum_i s_i s_i' of the sandwich scores.
 *  @param design Weighted fit design.  @param xtx_inverse p x p (X'WX)^-1.  @param residuals n residuals.
 *  @param weights Case weights or NULL.  @param residual_df n - p (HC1 multiplier n / residual_df).
 *  @param estimator HC0-HC3.  @param out Receives the p x p row-major covariance.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("LM covariance: unrecognized HC estimator"),
 *          DATAMUNGE_DOMAIN_ERROR (leverage one), DATAMUNGE_OVERFLOW ("LM covariance: entry exceeds
 *          finite double range") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_heteroscedastic_covariance(
    const datamunge_stats_LmDesign* design, const double* xtx_inverse, const double* residuals, const double* weights,
    size_t residual_df, datamunge_stats_HcCovariance estimator, double* out);

/** @brief Newey-West covariance with Bartlett weights 1 - lag / (max_lag + 1).
 *  @param design Weighted fit design.  @param xtx_inverse p x p (X'WX)^-1.  @param residuals n residuals.
 *  @param weights Case weights or NULL.  @param residual_df n - p.
 *  @param max_lag Largest lag (0 gives HC0, or HC1 when adjusting).
 *  @param adjust_degrees_of_freedom Nonzero multiplies by n / residual_df.
 *  @param out Receives the p x p row-major covariance.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("LM Newey-West covariance: lag must be less than
 *          fitted row count"), DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_newey_west_covariance(
    const datamunge_stats_LmDesign* design, const double* xtx_inverse, const double* residuals, const double* weights,
    size_t residual_df, size_t max_lag, int adjust_degrees_of_freedom, double* out);

/** @brief Multiway cluster-robust covariance of the HC0 scores (see cluster_covariance.h).
 *  @param design Weighted fit design.  @param xtx_inverse p x p (X'WX)^-1.  @param residuals n residuals.
 *  @param weights Case weights or NULL.  @param residual_df n - p.
 *  @param labels @p ndims arrays of n cluster labels (lengths are the caller's to check).
 *  @param ndims Clustering dimensions.
 *  @param finite_sample_adjustment Nonzero applies G/(G-1) (n-1)/residual_df per component.
 *  @param out Receives the result (release with datamunge_stats_ClusterCovarianceResult_free()).
 *  @return DATAMUNGE_OK, the datamunge_stats_cluster_covariance_from_scores() errors or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_cluster_robust_covariance(
    const datamunge_stats_LmDesign* design, const double* xtx_inverse, const double* residuals, const double* weights,
    size_t residual_df, const int64_t* const* labels, size_t ndims, int finite_sample_adjustment,
    datamunge_stats_ClusterCovarianceResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LM_COVARIANCE_H */
