/** @file proportion_test.h
 *  @brief Proportion, binomial, risk-ratio, Poisson-rate and Cochran-Armitage inference.
 *
 *  C++: datamunge/stats/proportion_test.hpp wraps this API. Test functions fill an initialized
 *  datamunge_stats_HypothesisTestResult (replaced on success, untouched on failure).
 */
#ifndef DATAMUNGE_STATS_PROPORTION_TEST_H
#define DATAMUNGE_STATS_PROPORTION_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Newcombe hybrid-score interval for a difference of proportions (C++ ProportionDifferenceInterval). */
typedef struct datamunge_stats_ProportionDifferenceInterval {
  double difference; /**< First proportion minus second. */
  double lower;      /**< Lower bound. */
  double upper;      /**< Upper bound. */
} datamunge_stats_ProportionDifferenceInterval;

/** @brief Score interval for a risk ratio (C++ RiskRatioInterval; has_estimate replaces std::optional). */
typedef struct datamunge_stats_RiskRatioInterval {
  int has_estimate; /**< 0 when both success counts are zero. */
  double estimate;  /**< First proportion divided by the second (0 when absent). */
  double lower;     /**< Lower bound. */
  double upper;     /**< Upper bound (may be +inf). */
} datamunge_stats_RiskRatioInterval;

/** @brief Exact Poisson rate or rate-ratio interval (C++ PoissonRateInterval). */
typedef struct datamunge_stats_PoissonRateInterval {
  int has_estimate; /**< 0 for a ratio of two zero counts. */
  double estimate;  /**< Rate or ratio (0 when absent). */
  double lower;     /**< Lower bound. */
  double upper;     /**< Upper bound (may be +inf). */
} datamunge_stats_PoissonRateInterval;

/** @brief One-sample score test of a proportion (prop.test) with a Wilson interval.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("proportion test: invalid null probability",
 *          "proportion_test_one_sample: n must be > 0", "proportion_test_one_sample: successes must be <= n",
 *          "proportion_test: require 0 < null p < 1; use binomial_test for endpoints", the shared checks)
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_proportion_test_one_sample(
    size_t successes, size_t n, double p, datamunge_stats_Alternative alternative, int correct, double conf_level,
    datamunge_stats_HypothesisTestResult* out);

/** @brief Two-sample pooled score test of equal proportions with a Wald difference interval.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("proportion_test_two_sample: n1 and n2 must be > 0",
 *          "proportion_test_two_sample: successes must be <= n", the shared checks) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_proportion_test_two_sample(
    size_t successes1, size_t n1, size_t successes2, size_t n2, datamunge_stats_Alternative alternative, int correct,
    double conf_level, datamunge_stats_HypothesisTestResult* out);

/** @brief Exact binomial test with a Clopper-Pearson interval.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("proportion test: invalid null probability",
 *          "binomial_test: n must be > 0", "binomial_test: successes must be <= n", the shared checks), an
 *          incomplete-beta error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_binomial_test(size_t successes, size_t n, double p,
                                                               datamunge_stats_Alternative alternative,
                                                               double conf_level,
                                                               datamunge_stats_HypothesisTestResult* out);

/** @brief Newcombe hybrid-score interval for p1 - p2.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("newcombe_difference_interval: invalid counts",
 *          the confidence check). */
DATAMUNGE_C_API datamunge_status datamunge_stats_newcombe_difference_interval(
    size_t successes1, size_t n1, size_t successes2, size_t n2, double confidence_level,
    datamunge_stats_ProportionDifferenceInterval* out);

/** @brief Inverted constrained-score interval for the risk ratio p1 / p2 (long double score).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("risk_ratio_score_interval: invalid counts",
 *          the confidence check). */
DATAMUNGE_C_API datamunge_status datamunge_stats_risk_ratio_score_interval(size_t successes1, size_t n1,
                                                                           size_t successes2, size_t n2,
                                                                           double confidence_level,
                                                                           datamunge_stats_RiskRatioInterval* out);

/** @brief Exact gamma-quantile interval for a Poisson rate events / exposure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("Poisson rate interval: exposure must be positive
 *          and finite", the confidence check) or a gamma-quantile error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_poisson_rate_interval(size_t events, double exposure,
                                                                       double confidence_level,
                                                                       datamunge_stats_PoissonRateInterval* out);

/** @brief Conditional (beta-odds) exact interval for a ratio of two Poisson rates.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (exposure or confidence checks) or an
 *          incomplete-beta error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_poisson_rate_ratio_interval(
    size_t events1, double exposure1, size_t events2, double exposure2, double confidence_level,
    datamunge_stats_PoissonRateInterval* out);

/** @brief Cochran-Armitage trend test (statistic = signed z) over ordered groups.
 *  @param successes Per-group successes.  @param n_successes Their count.
 *  @param trials Per-group trials.  @param n_trials Their count (at least 2).
 *  @param scores Group scores, or NULL/empty for 1, 2, ...  @param n_scores Their count (0 or n_trials).
 *  @param alternative Tail.  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("cochran_armitage_test: mismatched inputs or too few
 *          groups", "...: scores must be finite", "...: scores must vary", "...: invalid counts",
 *          "...: outcomes must vary", the alternative check) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cochran_armitage_test(
    const size_t* successes, size_t n_successes, const size_t* trials, size_t n_trials, const double* scores,
    size_t n_scores, datamunge_stats_Alternative alternative, datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_PROPORTION_TEST_H */
