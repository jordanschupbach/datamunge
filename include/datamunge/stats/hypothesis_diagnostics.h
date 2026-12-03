/** @file hypothesis_diagnostics.h
 *  @brief Pooled rank tables, exact finite-support calibration of binomial and Fisher tests and
 *         the Student null reference plot.
 *
 *  Tables are returned column by column (column-major) as plain doubles; the C++ wrapper
 *  (datamunge/stats/hypothesis_diagnostics.hpp) turns them into DataFrames, adds the label
 *  columns and assembles hypothesis_test_table(), which has no numerical part.
 */
#ifndef DATAMUNGE_STATS_HYPOTHESIS_DIAGNOSTICS_H
#define DATAMUNGE_STATS_HYPOTHESIS_DIAGNOSTICS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Number of columns of datamunge_stats_binomial_rejection_table(): successes,
 *         null_probability, exact_p, score_p, reject_exact, reject_score. */
#define DATAMUNGE_STATS_BINOMIAL_REJECTION_COLUMNS 6
/** @brief Number of columns of datamunge_stats_binomial_operating_characteristics(): n,
 *         exact_size, score_size, exact_power, score_power. */
#define DATAMUNGE_STATS_BINOMIAL_OC_COLUMNS 5
/** @brief Number of columns of datamunge_stats_fisher_exact_support(): top_left, probability,
 *         selected. */
#define DATAMUNGE_STATS_FISHER_SUPPORT_COLUMNS 3

/** @brief Pooled x,y values and their average one-based ranks (Wilcoxon rank-sum).
 *  @param x First sample.  @param nx Its size.  @param y Second sample.  @param ny Its size.
 *  @param values Receives the nx + ny pooled values (caller buffer).
 *  @param ranks Receives their average ranks (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("hypothesis test: too few observations",
 *          "hypothesis test: observations must be finite") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_rank_sum_table(const double* x, size_t nx, const double* y,
                                                                size_t ny, double* values, double* ranks);

/** @brief Exact-binomial and score-test p-values and rejections for every count 0..n.
 *  @param n Positive trial count (n + 1 representable).  @param p Null probability in (0, 1).
 *  @param alpha Rejection threshold in (0, 1).  @param alternative Tail.
 *  @param correct Nonzero for the score continuity correction.
 *  @param out Receives a library-allocated array of 6 (n + 1) doubles, column-major in the order of
 *         DATAMUNGE_STATS_BINOMIAL_REJECTION_COLUMNS (rejections as 0/1); free with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (the shared alternative and confidence checks,
 *          "binomial_rejection_table: positive n and 0<p<1 required") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_binomial_rejection_table(size_t n, double p, double alpha,
                                                                          datamunge_stats_Alternative alternative,
                                                                          int correct, double** out);

/** @brief Exact size and power of the binomial rejection rules at each sample size.
 *  @param sizes Trial counts.  @param m Their number.  @param p_null Null probability in (0, 1).
 *  @param p_true True probability in [0, 1].  @param alpha Threshold.  @param alternative Tail.
 *  @param correct Score continuity correction.
 *  @param out Receives 5 m doubles, column-major in the order of DATAMUNGE_STATS_BINOMIAL_OC_COLUMNS
 *         (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("binomial_operating_characteristics: nonempty sizes
 *          and 0<=p_true<=1 required", the errors of datamunge_stats_binomial_rejection_table()) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_binomial_operating_characteristics(
    const size_t* sizes, size_t m, double p_null, double p_true, double alpha,
    datamunge_stats_Alternative alternative, int correct, double* out);

/** @brief Fisher's conditional hypergeometric support of the 2x2 table [[a, b], [c, d]] and the
 *         tail selected by @p alternative (two-sided: probability within relative 1e-7 of the observed).
 *  @param a Top-left.  @param b Top-right.  @param c Bottom-left.  @param d Bottom-right.
 *  @param alternative Tail.
 *  @param out Receives a library-allocated array of 3 count doubles, column-major in the order of
 *         DATAMUNGE_STATS_FISHER_SUPPORT_COLUMNS (selected as 0/1); free with datamunge_free().
 *  @param count Receives the number of feasible top-left counts.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (the errors of datamunge_stats_fisher_exact_test_2x2())
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fisher_exact_support(size_t a, size_t b, size_t c, size_t d,
                                                                      datamunge_stats_Alternative alternative,
                                                                      double** out, size_t* count);

/** @brief Draws the Student null density with the p-value tails beyond @p statistic shaded.
 *  @param p Builder (normally an empty plot).  @param statistic Finite t statistic.
 *  @param df Positive finite degrees of freedom.  @param alternative Tail.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (the shared alternative check, "t_test_reference_plot:
 *          finite statistic and positive finite df required"), DATAMUNGE_NO_MEMORY or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_t_test_reference_plot(datamunge_plot_PlotBuilder* p,
                                                                       double statistic, double df,
                                                                       datamunge_stats_Alternative alternative);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_HYPOTHESIS_DIAGNOSTICS_H */
