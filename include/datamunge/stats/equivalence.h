/** @file equivalence.h
 *  @brief Two one-sided tests (TOST) for means and Wald or Farrington–Manning noninferiority tests
 *         for a difference of proportions.
 *
 *  C++: datamunge/stats/equivalence.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_EQUIVALENCE_H
#define DATAMUNGE_STATS_EQUIVALENCE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief TOST margins and level (C++ defaults: margins 0, alpha 0.05, Welch). */
typedef struct datamunge_stats_TostOptions {
  double lower_margin; /**< Lower equivalence bound. */
  double upper_margin; /**< Upper equivalence bound (greater than the lower). */
  double alpha;        /**< Level of each one-sided test in (0, 0.5). */
  int equal_variance;  /**< Two-sample only: nonzero for the pooled variance instead of Welch. */
} datamunge_stats_TostOptions;

/** @brief TOST result. */
typedef struct datamunge_stats_TostResult {
  double estimate;  /**< Mean or mean difference. */
  double std_error; /**< Standard error of the estimate. */
  double df;        /**< Degrees of freedom. */
  double t_lower;   /**< (estimate - lower margin) / SE. */
  double t_upper;   /**< (estimate - upper margin) / SE. */
  double p_lower;   /**< Upper-tail p-value of t_lower. */
  double p_upper;   /**< Lower-tail p-value of t_upper. */
  double p_value;   /**< max(p_lower, p_upper). */
  double conf_low;  /**< Lower limit of the 100(1 - 2 alpha)% interval. */
  double conf_high; /**< Upper limit of that interval. */
  int equivalent;   /**< Nonzero when both one-sided tests reject. */
} datamunge_stats_TostResult;

/** @brief One-sample TOST for the mean of @p x.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("tost: each sample needs at least two finite
 *          values", "tost: need finite margins with lower < upper", "tost: alpha must be in (0,
 *          0.5)", "tost: standard error must be positive"), or an error of the t distribution. */
DATAMUNGE_C_API datamunge_status datamunge_stats_tost_mean(const double* x, size_t n,
                                                          const datamunge_stats_TostOptions* options,
                                                          datamunge_stats_TostResult* out);

/** @brief Two-sample TOST for the mean difference of @p x and @p y (Welch or pooled).
 *  @return As datamunge_stats_tost_mean(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_tost_mean_difference(const double* x, size_t nx, const double* y,
                                                                     size_t ny,
                                                                     const datamunge_stats_TostOptions* options,
                                                                     datamunge_stats_TostResult* out);

/** @brief Variance used by the noninferiority test of a risk difference. */
typedef enum datamunge_stats_RiskDifferenceMethod {
  DATAMUNGE_STATS_RISK_DIFFERENCE_WALD = 0,              /**< Unrestricted (Wald) variance. */
  DATAMUNGE_STATS_RISK_DIFFERENCE_FARRINGTON_MANNING = 1 /**< Variance at the restricted MLE. */
} datamunge_stats_RiskDifferenceMethod;

/** @brief Noninferiority test result. */
typedef struct datamunge_stats_RiskDifferenceTest {
  double estimate;      /**< p1 - p2. */
  double statistic;     /**< z = (p1 - p2 + m) / sqrt(V). */
  double p_value;       /**< One-sided p-value 1 - Phi(z). */
  double restricted_p1; /**< Restricted p1 on the null boundary (observed for Wald). */
  double restricted_p2; /**< Restricted p2 = p1 + m (observed for Wald). */
  double conf_low;      /**< Lower limit of the 100(1 - 2 alpha)% interval. */
  double conf_high;     /**< Upper limit of that interval. */
  int noninferior;      /**< Nonzero when H0 is rejected. */
} datamunge_stats_RiskDifferenceTest;

/** @brief Noninferiority test of H0: p1 - p2 <= -margin from two binomial samples.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("noninferiority_risk_difference: need positive
 *          sizes and counts not above them", "...: margin must be in (0, 1) and alpha in (0, 0.5)",
 *          "...: Wald variance is zero"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_noninferiority_risk_difference(
    size_t successes1, size_t n1, size_t successes2, size_t n2, double margin, double alpha,
    datamunge_stats_RiskDifferenceMethod method, datamunge_stats_RiskDifferenceTest* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_EQUIVALENCE_H */
