/** @file group_comparison_plots.h
 *  @brief Pairwise group tests with multiplicity adjustment, and the group comparison plot
 *         (box or raincloud per group, jittered points, significance brackets).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("pairwise_group_tests: need at least two groups", "plot_group_comparison: one name per
 *  group", "plot_group_comparison: alpha must lie in (0, 1)"), the errors of the Welch t-test and
 *  the Wilcoxon rank-sum test, plot verb errors, DATAMUNGE_NO_MEMORY.
 *
 *  The jitter draws come from datamunge_random_uniform() on a 64-bit Mersenne Twister seeded
 *  with @c seed (the C++ code used std::uniform_real_distribution, so the jitter differs).
 *
 *  C++: datamunge/stats/group_comparison_plots.hpp (PairwiseTest, GroupPairTest,
 *  GroupPlotStyle, pairwise_group_tests(), plot_group_comparison()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_GROUP_COMPARISON_PLOTS_H
#define DATAMUNGE_STATS_GROUP_COMPARISON_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/p_adjust.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Test used for each pair of groups (C++ PairwiseTest). */
typedef enum datamunge_stats_PairwiseTest {
  DATAMUNGE_STATS_PAIRWISE_WELCH = 0,   /**< Welch t-test; estimate is the difference in means. */
  DATAMUNGE_STATS_PAIRWISE_RANK_SUM = 1 /**< Wilcoxon rank-sum test; estimate is the difference in medians. */
} datamunge_stats_PairwiseTest;

/** @brief One pairwise comparison (C++ GroupPairTest; same layout). */
typedef struct datamunge_stats_GroupPairTest {
  size_t first;      /**< Index of the first group. */
  size_t second;     /**< Index of the second group. */
  double estimate;   /**< Second minus first: difference in means (Welch) or medians (rank sum). */
  double statistic;  /**< t or W. */
  double p_value;    /**< Unadjusted two-sided p-value. */
  double p_adjusted; /**< p-value adjusted over all pairs. */
} datamunge_stats_GroupPairTest;

/** @brief Display style per group (C++ GroupPlotStyle). */
typedef enum datamunge_stats_GroupPlotStyle {
  DATAMUNGE_STATS_GROUP_PLOT_BOX = 0,      /**< Box plots with jittered points. */
  DATAMUNGE_STATS_GROUP_PLOT_RAINCLOUD = 1 /**< Half density, a narrow box and jittered points. */
} datamunge_stats_GroupPlotStyle;

/** @brief Tests every pair i < j of groups (in that order) and adjusts the p-values.
 *  @param groups Group values.  @param sizes Their lengths.  @param k Number of groups (>= 2).
 *  @param test Pairwise test.  @param adjust Adjustment method.
 *  @param out Receives k (k - 1) / 2 results (datamunge_alloc; release with datamunge_free).
 *  @param n_out Receives their number.
 *  @return DATAMUNGE_OK or an error from the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pairwise_group_tests(const double* const* groups, const size_t* sizes,
                                                                     size_t k, datamunge_stats_PairwiseTest test,
                                                                     datamunge_stats_PAdjustMethod adjust,
                                                                     datamunge_stats_GroupPairTest** out,
                                                                     size_t* n_out);

/** @brief Group comparison plot (C++ plot_group_comparison()).
 *  @param p Builder (normally an empty plot).
 *  @param groups Group values.  @param sizes Their lengths.  @param k Number of groups.
 *  @param names Group names (none: 1, 2, ...).  @param n_names Their number (0 or k).
 *  @param test Pairwise test.  @param adjust Adjustment method.  @param style Display style.
 *  @param alpha Significance level of the brackets, in (0, 1).
 *  @param significant_only Nonzero to draw only brackets with adjusted p below @p alpha.
 *  @param seed Jitter seed.
 *  @return DATAMUNGE_OK or an error from the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_group_comparison(
    datamunge_plot_PlotBuilder* p, const double* const* groups, const size_t* sizes, size_t k,
    const datamunge_text* names, size_t n_names, datamunge_stats_PairwiseTest test,
    datamunge_stats_PAdjustMethod adjust, datamunge_stats_GroupPlotStyle style, double alpha, int significant_only,
    uint64_t seed);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GROUP_COMPARISON_PLOTS_H */
