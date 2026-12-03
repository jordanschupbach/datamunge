/** @file rdd.h
 *  @brief Regression discontinuity designs: local polynomial estimates with conventional, bias-corrected
 *         and robust inference (sharp and fuzzy), MSE-optimal bandwidths (rdrobust's "mserd"), and the
 *         McCrary density test.
 *
 *  C++: datamunge/causal/rdd.hpp wraps this API (datamunge::causal::regression_discontinuity,
 *  rd_bandwidths, rd_density_test).
 *
 *  Reference: S. Calonico, M. D. Cattaneo and R. Titiunik (2014), Robust nonparametric confidence
 *  intervals for regression-discontinuity designs, Econometrica 82, 2295-2326; J. McCrary (2008),
 *  Manipulation of the running variable in the regression discontinuity design, J. Econometrics 142,
 *  698-714.
 */
#ifndef DATAMUNGE_CAUSAL_RDD_H
#define DATAMUNGE_CAUSAL_RDD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Kernel of the local polynomial fits. */
typedef enum datamunge_causal_RdKernel {
  DATAMUNGE_CAUSAL_RD_TRIANGULAR = 0,   /**< K(u) = 1 - |u| on |u| <= 1. */
  DATAMUNGE_CAUSAL_RD_EPANECHNIKOV = 1, /**< K(u) = 3/4 (1 - u^2) on |u| <= 1. */
  DATAMUNGE_CAUSAL_RD_UNIFORM = 2       /**< K(u) = 1/2 on |u| <= 1. */
} datamunge_causal_RdKernel;

/** @brief Residuals of the variance estimator. */
typedef enum datamunge_causal_RdVariance {
  DATAMUNGE_CAUSAL_RD_NEAREST_NEIGHBOR = 0, /**< Nearest-neighbour residuals. */
  DATAMUNGE_CAUSAL_RD_HC0 = 1,              /**< Fitted-value residuals. */
  DATAMUNGE_CAUSAL_RD_HC1 = 2,              /**< Scaled by sqrt(n / (n - k)). */
  DATAMUNGE_CAUSAL_RD_HC2 = 3,              /**< Scaled by 1 / sqrt(1 - h_ii). */
  DATAMUNGE_CAUSAL_RD_HC3 = 4               /**< Scaled by 1 / (1 - h_ii). */
} datamunge_causal_RdVariance;

/** @brief Estimation options. */
typedef struct datamunge_causal_RdOptions {
  double cutoff;                       /**< Treated when the running variable is at or above this. */
  int order;                           /**< Polynomial order p. */
  int bias_order;                      /**< Bias-correction order q; negative means p + 1. */
  int derivative;                      /**< Derivative estimated at the cutoff. */
  datamunge_causal_RdKernel kernel;    /**< Kernel. */
  datamunge_causal_RdVariance variance; /**< Variance estimator. */
  int matches;                         /**< Nearest-neighbour matches (at least 1). */
  double bandwidth;                    /**< Main bandwidth h; NaN selects it. */
  double bias_bandwidth;               /**< Bias bandwidth b; NaN selects it (or uses h when h is given). */
  double confidence;                   /**< Level of the normal confidence intervals. */
  bool mass_point_adjust;              /**< Count distinct values and enforce 10 per side when ties are heavy. */
  bool sharp_bandwidth;                /**< In fuzzy designs, select bandwidths for the outcome alone. */
} datamunge_causal_RdOptions;

/** @brief Defaults: cutoff 0, local linear with quadratic bias correction, level jump, triangular kernel,
 *         3 nearest-neighbour matches, selected bandwidths, 95% intervals, mass-point adjustment.
 *  @return The options. */
DATAMUNGE_C_INLINE datamunge_causal_RdOptions datamunge_causal_RdOptions_default(void) {
  datamunge_causal_RdOptions o = {0.0,
                                  1,
                                  -1,
                                  0,
                                  DATAMUNGE_CAUSAL_RD_TRIANGULAR,
                                  DATAMUNGE_CAUSAL_RD_NEAREST_NEIGHBOR,
                                  3,
                                  NAN,
                                  NAN,
                                  0.95,
                                  true,
                                  false};
  return o;
}

/** @brief Selected bandwidths and the quantities behind them. */
typedef struct datamunge_causal_RdBandwidths {
  double h;              /**< MSE-optimal main bandwidth. */
  double b;              /**< MSE-optimal bias bandwidth. */
  double pilot;          /**< Rule-of-thumb pilot bandwidth. */
  double d;              /**< Pilot bandwidth of the derivative estimate entering b. */
  bool mass_points;      /**< At least 20 percent of one side's values are repeats. */
  size_t distinct_left;  /**< Distinct running values below the cutoff. */
  size_t distinct_right; /**< Distinct running values at or above the cutoff. */
} datamunge_causal_RdBandwidths;

/** @brief An estimate with normal inference. */
typedef struct datamunge_causal_RdEstimate {
  double estimate;       /**< Point estimate. */
  double standard_error; /**< Standard error. */
  double z;              /**< estimate / standard_error. */
  double p_value;        /**< Two-sided normal p-value. */
  double lower;          /**< Lower confidence limit. */
  double upper;          /**< Upper confidence limit. */
} datamunge_causal_RdEstimate;

/** @brief Regression discontinuity result. */
typedef struct datamunge_causal_RdResult {
  datamunge_causal_RdEstimate conventional;             /**< Conventional estimate and inference. */
  datamunge_causal_RdEstimate bias_corrected;           /**< Bias-corrected estimate, conventional SE. */
  datamunge_causal_RdEstimate robust;                   /**< Bias-corrected estimate, robust SE. */
  datamunge_causal_RdEstimate first_stage_conventional; /**< Fuzzy: treatment jump, conventional. */
  datamunge_causal_RdEstimate first_stage_robust;       /**< Fuzzy: treatment jump, robust. */
  bool fuzzy;                                           /**< A treatment variable was given. */
  double h_left;                                        /**< Main bandwidth below the cutoff. */
  double h_right;                                       /**< Main bandwidth above the cutoff. */
  double b_left;                                        /**< Bias bandwidth below the cutoff. */
  double b_right;                                       /**< Bias bandwidth above the cutoff. */
  double left_limit;                                    /**< Fitted limit from below. */
  double right_limit;                                   /**< Fitted limit from above. */
  size_t n_left;                                        /**< Observations below the cutoff. */
  size_t n_right;                                       /**< Observations at or above the cutoff. */
  size_t effective_left;                                /**< Below the cutoff with positive weight at h. */
  size_t effective_right;                               /**< Above the cutoff with positive weight at h. */
} datamunge_causal_RdResult;

/** @brief MSE-optimal bandwidths (rdrobust's "mserd" selector).
 *  @param outcome Outcomes.
 *  @param outcome_count Their number (must equal @p n).
 *  @param running Running variable.
 *  @param n Observations.
 *  @param treatment Treatment for fuzzy designs, or NULL.
 *  @param treatment_count 0 for a sharp design, else @p n.
 *  @param options Options (NULL for the defaults).
 *  @param[out] out The bandwidths.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("regression_discontinuity: input sizes differ",
 *          "regression_discontinuity: inputs must be finite", "regression_discontinuity: need 0 <= derivative
 *          <= order < bias_order", "regression_discontinuity: matches must be at least 1",
 *          "regression_discontinuity: confidence must be in (0, 1)", "regression_discontinuity: cutoff must
 *          be finite", "regression_discontinuity: too few observations on a side of the cutoff");
 *          DATAMUNGE_RUNTIME_ERROR ("regression_discontinuity: singular local polynomial fit (too few distinct
 *          running-variable values in a bandwidth)"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_causal_rd_bandwidths(const double* outcome, size_t outcome_count,
                                                                const double* running, size_t n,
                                                                const double* treatment, size_t treatment_count,
                                                                const datamunge_causal_RdOptions* options,
                                                                datamunge_causal_RdBandwidths* out);

/** @brief Local polynomial regression discontinuity estimate (sharp, or fuzzy with a treatment).
 *  @param outcome Outcomes.
 *  @param outcome_count Their number (must equal @p n).
 *  @param running Running variable.
 *  @param n Observations.
 *  @param treatment Treatment for fuzzy designs, or NULL.
 *  @param treatment_count 0 for a sharp design, else @p n.
 *  @param options Options (NULL for the defaults).
 *  @param[out] out The result.
 *  @return DATAMUNGE_OK; the errors of datamunge_causal_rd_bandwidths(); DATAMUNGE_INVALID_ARGUMENT
 *          ("regression_discontinuity: bandwidths must be positive"); DATAMUNGE_RUNTIME_ERROR
 *          ("regression_discontinuity: the treatment does not jump at the cutoff"); normal distribution
 *          errors. */
DATAMUNGE_C_API datamunge_status datamunge_causal_regression_discontinuity(const double* outcome, size_t outcome_count,
                                                                           const double* running, size_t n,
                                                                           const double* treatment,
                                                                           size_t treatment_count,
                                                                           const datamunge_causal_RdOptions* options,
                                                                           datamunge_causal_RdResult* out);

/** @brief McCrary density test result; release with datamunge_causal_RdDensityTest_free(). */
typedef struct datamunge_causal_RdDensityTest {
  double log_difference; /**< log f+ - log f-. */
  double standard_error; /**< Asymptotic standard error. */
  double z;              /**< log_difference / standard_error. */
  double p_value;        /**< Two-sided normal p-value. */
  double density_left;   /**< Local linear density from below. */
  double density_right;  /**< Local linear density from above. */
  double bin_width;      /**< Histogram bin width. */
  double bandwidth;      /**< Local linear bandwidth. */
  double* bin_centers;   /**< Bin centres (no bin straddles the cutoff). */
  double* bin_heights;   /**< Normalised bin heights, count / (n b). */
  size_t bin_count;      /**< Number of bins. */
} datamunge_causal_RdDensityTest;

/** @brief Releases @p test's arrays and zeroes it (NULL is ignored).
 *  @param test The test. */
DATAMUNGE_C_API void datamunge_causal_RdDensityTest_free(datamunge_causal_RdDensityTest* test);

/** @brief McCrary test of a jump in the running variable's density at the cutoff.
 *  @param running Running variable.
 *  @param n Observations.
 *  @param cutoff Cutoff.
 *  @param bin_width Bin width, or NaN for 2 sd / sqrt(n).
 *  @param bandwidth Local linear bandwidth, or NaN to select it.
 *  @param[out] out The test.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("rd_density_test: values must be finite",
 *          "rd_density_test: need at least 10 observations on each side", "rd_density_test: widths must be
 *          positive"); DATAMUNGE_RUNTIME_ERROR ("rd_density_test: singular local fit", "rd_density_test: cannot
 *          select a bandwidth; pass one", "rd_density_test: fewer than two bins within the bandwidth on a
 *          side", "rd_density_test: zero density estimate on a side"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_causal_rd_density_test(const double* running, size_t n, double cutoff,
                                                                  double bin_width, double bandwidth,
                                                                  datamunge_causal_RdDensityTest* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CAUSAL_RDD_H */
