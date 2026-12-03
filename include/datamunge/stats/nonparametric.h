/** @file nonparametric.h
 *  @brief Classical rank and sign inference (Kendall, Jonckheere-Terpstra, median quadrant, sign,
 *         exact signed rank, Mood median, van der Waerden, Kruskal-Wallis over groups, Friedman)
 *         and the two-sample empirical CDF plot.
 *
 *  Results are written to a caller-initialized datamunge_stats_HypothesisTestResult (see
 *  datamunge_stats_HypothesisTestResult_init()), replaced only on success; release it with
 *  datamunge_stats_HypothesisTestResult_clear(). Groups and blocks are read-only vector views
 *  (any stride). Every sample must be finite (the shared check_sample() messages: "hypothesis test:
 *  too few observations", "hypothesis test: observations must be finite"); alternatives are checked by
 *  datamunge_stats_detail_check_alternative() ("hypothesis test: invalid alternative").
 *
 *  C++: datamunge/stats/nonparametric.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_NONPARAMETRIC_H
#define DATAMUNGE_STATS_NONPARAMETRIC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Kendall rank-correlation test: exact permutation tail for at most 50 untied pairs, else
 *         the tie-corrected normal approximation (C++ kendall_correlation_test()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (alternative, the kendall_tau() checks, "Kendall
 *          test: both margins must vary"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kendall_correlation_test(const double* x, size_t nx, const double* y,
                                                                         size_t ny, datamunge_stats_Alternative alternative,
                                                                         datamunge_stats_HypothesisTestResult* out);

/** @brief Jonckheere-Terpstra test for ordered groups through the Kendall test of group index
 *         against value (C++ jonckheere_terpstra_test()).
 *  @param groups At least two nonempty finite groups.  @param k Their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("nonparametric test: need at least two
 *          groups", the sample, alternative and Kendall errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_jonckheere_terpstra_test(const datamunge_cvec_f64* groups, size_t k,
                                                                         datamunge_stats_Alternative alternative,
                                                                         datamunge_stats_HypothesisTestResult* out);

/** @brief Median quadrant association test: Fisher exact test of the signs about the medians
 *         (C++ quadrant_test()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (sample checks with at least two values,
 *          "quadrant test: lengths differ", "quadrant test: median signs must vary in both retained
 *          margins", the Fisher errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_quadrant_test(const double* x, size_t nx, const double* y, size_t ny,
                                                              datamunge_stats_Alternative alternative,
                                                              datamunge_stats_HypothesisTestResult* out);

/** @brief Exact binomial sign test of a median (C++ sign_test()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (sample, alternative, "sign test: median must be
 *          finite", "sign test: every value equals the null median"); a binomial tail error;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_sign_test(const double* values, size_t n, double median,
                                                          datamunge_stats_Alternative alternative,
                                                          datamunge_stats_HypothesisTestResult* out);

/** @brief Sign test of the paired differences x - y about zero (C++ paired_sign_test()).
 *  @return As datamunge_stats_sign_test(), plus "paired test: lengths differ" and the sample checks
 *          of x, y and the differences. */
DATAMUNGE_C_API datamunge_status datamunge_stats_paired_sign_test(const double* x, size_t nx, const double* y,
                                                                 size_t ny, datamunge_stats_Alternative alternative,
                                                                 datamunge_stats_HypothesisTestResult* out);

/** @brief Wilcoxon signed-rank test of paired differences: exact for at most 100 nonzero
 *         differences, else the normal approximation (C++ wilcoxon_paired_test()).
 *  @return As datamunge_stats_wilcoxon_signed_rank_exact_test() or
 *          datamunge_stats_wilcoxon_signed_rank_test(), plus the paired-difference checks. */
DATAMUNGE_C_API datamunge_status datamunge_stats_wilcoxon_paired_test(const double* x, size_t nx, const double* y,
                                                                     size_t ny, datamunge_stats_Alternative alternative,
                                                                     datamunge_stats_HypothesisTestResult* out);

/** @brief Exact conditional signed-rank test with average ranks for ties (C++
 *         wilcoxon_signed_rank_exact_test()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (sample, alternative, "exact signed rank:
 *          invalid null location", "exact signed rank: need at most 100 finite nonzero
 *          differences", the sample check of the nonzero differences); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_wilcoxon_signed_rank_exact_test(
    const double* values, size_t n, double mu, datamunge_stats_Alternative alternative,
    datamunge_stats_HypothesisTestResult* out);

/** @brief Mood's median test: Pearson chi-square of the counts above and below the pooled median
 *         (C++ median_test()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (group checks, the chi-square errors);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_median_test(const datamunge_cvec_f64* groups, size_t k,
                                                            datamunge_stats_HypothesisTestResult* out);

/** @brief Van der Waerden normal-scores test (C++ van_der_waerden_test()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (group checks, "van der Waerden test: no score
 *          variation"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_van_der_waerden_test(const datamunge_cvec_f64* groups, size_t k,
                                                                     datamunge_stats_HypothesisTestResult* out);

/** @brief Kruskal-Wallis test of separate groups (C++ kruskal_wallis_test(groups); see
 *         datamunge_stats_kruskal_wallis_test() for concatenated values).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (group checks, the Kruskal-Wallis errors);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kruskal_wallis_test_groups(const datamunge_cvec_f64* groups, size_t k,
                                                                           datamunge_stats_HypothesisTestResult* out);

/** @brief Friedman rank-sum test of complete blocks with tie correction (C++ friedman_test()).
 *  @param blocks One view per block, all of the same length (the treatments).  @param n Blocks.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Friedman test: need at least two blocks and
 *          treatments", "Friedman test: ragged blocks", sample checks, "Friedman test: no
 *          within-block variation"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_friedman_test(const datamunge_cvec_f64* blocks, size_t n,
                                                              datamunge_stats_HypothesisTestResult* out);

/** @brief Draws the empirical CDFs of two samples as step lines over their common range (C++
 *         empirical_cdf_plot()): title "Empirical distributions", axis labels "Observation" and
 *         "Cumulative probability", y limits (0, 1.17), x in blue (36, 105, 172) and y in orange
 *         (182, 83, 29).
 *  @param p Builder of the (normally empty) plot.
 *  @param x_label Legend label of @p x.  @param y_label Legend label of @p y.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (sample checks); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_empirical_cdf_plot(datamunge_plot_PlotBuilder* p, const double* x,
                                                                   size_t nx, const double* y, size_t ny,
                                                                   datamunge_text x_label, datamunge_text y_label);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_NONPARAMETRIC_H */
