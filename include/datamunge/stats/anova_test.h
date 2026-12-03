/** @file anova_test.h
 *  @brief Classical one-way tests on concatenated groups: equal- and unequal-variance ANOVA,
 *         Games-Howell comparisons, Levene/Brown-Forsythe, Bartlett and Fligner-Killeen scale
 *         tests, Kruskal-Wallis and Dunn's rank comparisons.
 *
 *  Every test takes the observations of all groups concatenated (@p values, @p n) and the group
 *  sizes in input order (@p group_sizes, @p k). Results with a method label are released with
 *  datamunge_stats_HypothesisTestResult_clear(); comparison arrays with datamunge_free().
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages ("<test>: need
 *  at least 2 groups", "<test>: invalid group size", "<test>: group sizes must sum to observations",
 *  "hypothesis test: too few observations", "hypothesis test: observations must be finite",
 *  "<test>: each group needs at least two observations", "<test>: each group needs positive finite
 *  variance", "unequal-variance comparison: result overflow", "group scale test: ...",
 *  "one_way_anova: positive finite within-group variation and residual df required",
 *  "fligner_killeen_test: all absolute deviations have the same rank", "kruskal_wallis_test: all
 *  values are tied", "dunn_test: all observations are tied", studentized range and distribution
 *  errors); DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/anova_test.hpp (one_way_anova(), welch_anova(), GamesHowellComparison,
 *  games_howell(), levene_test(), bartlett_test(), fligner_killeen_test(), kruskal_wallis_test(),
 *  DunnComparison, dunn_test()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_ANOVA_TEST_H
#define DATAMUNGE_STATS_ANOVA_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <datamunge/stats/p_adjust.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One Games-Howell contrast (C++ GamesHowellComparison, layout-identical). */
typedef struct datamunge_stats_GamesHowellComparison {
  size_t group1;             /**< Zero-based index of the later group. */
  size_t group2;             /**< Zero-based index of the earlier group. */
  double difference;         /**< Mean of group1 minus mean of group2. */
  double degrees_of_freedom; /**< Pair-specific Welch-Satterthwaite degrees of freedom. */
  double lower;              /**< Lower approximate simultaneous confidence bound. */
  double upper;              /**< Upper approximate simultaneous confidence bound. */
  double p_adjusted;         /**< Studentized-range upper tail within the whole family. */
} datamunge_stats_GamesHowellComparison;

/** @brief One pair of Dunn's comparisons (C++ DunnComparison, layout-identical). */
typedef struct datamunge_stats_DunnComparison {
  size_t group1;          /**< Zero-based index of the later group. */
  size_t group2;          /**< Zero-based index of the earlier group. */
  double rank_difference; /**< Pooled mean rank of group1 minus that of group2. */
  double statistic;       /**< Signed normal z statistic. */
  double p_value;         /**< Two-sided asymptotic p-value without adjustment. */
  double p_adjusted;      /**< p-value adjusted over the returned comparisons. */
} datamunge_stats_DunnComparison;

/** @brief Equal-variance one-way ANOVA F test (C++ one_way_anova()).
 *  @param values Concatenated observations.  @param n Their number.
 *  @param group_sizes Positive group sizes summing to n.  @param k Number of groups (>= 2).
 *  @param out Receives the result (statistic F, parameter1/2 the degrees of freedom).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_one_way_anova(const double* values, size_t n,
                                                              const size_t* group_sizes, size_t k,
                                                              datamunge_stats_HypothesisTestResult* out);

/** @brief Welch's unequal-variance one-way test (C++ welch_anova()); arguments as one_way_anova().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_welch_anova(const double* values, size_t n, const size_t* group_sizes,
                                                            size_t k, datamunge_stats_HypothesisTestResult* out);

/** @brief Games-Howell comparisons of all group pairs (j > i, j outer) (C++ games_howell()).
 *  @param confidence_level Simultaneous coverage in (0, 1).
 *  @param rows Receives k (k - 1) / 2 comparisons (datamunge_alloc; release with datamunge_free).
 *  @param n_rows Receives their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_games_howell(const double* values, size_t n,
                                                             const size_t* group_sizes, size_t k,
                                                             double confidence_level,
                                                             datamunge_stats_GamesHowellComparison** rows,
                                                             size_t* n_rows);

/** @brief Levene (mean-centred) or Brown-Forsythe (median-centred) test of equal variances
 *         (C++ levene_test()).
 *  @param median_center Nonzero for group medians.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_levene_test(const double* values, size_t n, const size_t* group_sizes,
                                                            size_t k, int median_center,
                                                            datamunge_stats_HypothesisTestResult* out);

/** @brief Bartlett's test of homogeneity of variances (C++ bartlett_test()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_bartlett_test(const double* values, size_t n,
                                                              const size_t* group_sizes, size_t k,
                                                              datamunge_stats_HypothesisTestResult* out);

/** @brief Fligner-Killeen test of homogeneity of variances (C++ fligner_killeen_test()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fligner_killeen_test(const double* values, size_t n,
                                                                     const size_t* group_sizes, size_t k,
                                                                     datamunge_stats_HypothesisTestResult* out);

/** @brief Tie-corrected Kruskal-Wallis rank sum test (C++ kruskal_wallis_test()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kruskal_wallis_test(const double* values, size_t n,
                                                                    const size_t* group_sizes, size_t k,
                                                                    datamunge_stats_HypothesisTestResult* out);

/** @brief Dunn's pairwise comparisons of pooled mean ranks (C++ dunn_test()).
 *  @param adjustment Multiplicity adjustment of the p-values.
 *  @param rows Receives k (k - 1) / 2 comparisons (datamunge_alloc; release with datamunge_free).
 *  @param n_rows Receives their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_dunn_test(const double* values, size_t n, const size_t* group_sizes,
                                                          size_t k, datamunge_stats_PAdjustMethod adjustment,
                                                          datamunge_stats_DunnComparison** rows, size_t* n_rows);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ANOVA_TEST_H */
