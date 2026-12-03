/** @file classical_tests.h
 *  @brief Classical rank, blocked and categorical hypothesis tests (Mann-Whitney, Siegel-Tukey,
 *         Ansari-Bradley, Kendall W, Page, Cochran Q, McNemar, Cochran-Mantel-Haenszel).
 *
 *  C++: datamunge/stats/classical_tests.hpp wraps this API. Every function fills an initialized
 *  datamunge_stats_HypothesisTestResult (see hypothesis_test_result.h), replaced only on success;
 *  release it with datamunge_stats_HypothesisTestResult_clear().
 */
#ifndef DATAMUNGE_STATS_CLASSICAL_TESTS_H
#define DATAMUNGE_STATS_CLASSICAL_TESTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Mann-Whitney U test: the Wilcoxon rank-sum test plus U / (nx ny) in estimate1.
 *  @param x First nonempty finite sample.  @param nx Its length.
 *  @param y Second nonempty finite sample.  @param ny Its length.
 *  @param alternative Tail.  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the rank-sum errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_mann_whitney_test(const double* x, size_t nx, const double* y,
                                                                   size_t ny, datamunge_stats_Alternative alternative,
                                                                   datamunge_stats_HypothesisTestResult* out);

/** @brief Siegel-Tukey scale test (alternating inward scores, normal approximation).
 *  @param x First nonempty finite sample.  @param nx Its length.
 *  @param y Second nonempty finite sample.  @param ny Its length.
 *  @param alternative Tail.  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (sample/alternative checks, "scale test: pooled
 *          scores have no variation"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_siegel_tukey_test(const double* x, size_t nx, const double* y,
                                                                   size_t ny, datamunge_stats_Alternative alternative,
                                                                   datamunge_stats_HypothesisTestResult* out);

/** @brief Ansari-Bradley scale test (symmetric inward scores, normal approximation).
 *  @param x First nonempty finite sample.  @param nx Its length.
 *  @param y Second nonempty finite sample.  @param ny Its length.
 *  @param alternative Tail.  @param out Initialized result, replaced on success.
 *  @return As datamunge_stats_siegel_tukey_test(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_ansari_bradley_test(const double* x, size_t nx, const double* y,
                                                                     size_t ny, datamunge_stats_Alternative alternative,
                                                                     datamunge_stats_HypothesisTestResult* out);

/** @brief Kendall's W from the Friedman test (W clamped to [0, 1] in estimate1).
 *  @param blocks One view per row (judge), all of the same length.  @param n Number of rows.
 *  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the Friedman errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kendall_w_test(const datamunge_cvec_f64* blocks, size_t n,
                                                                datamunge_stats_HypothesisTestResult* out);

/** @brief Page's ordered-alternative rank test (one-sided, normal approximation).
 *  @param blocks One view per row, all of the same length (columns in the prespecified order).
 *  @param n Number of rows.  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Page test: need at least two rows and columns",
 *          "Page test: ragged blocks", sample checks, "Page test: no within-block rank variation");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_page_trend_test(const datamunge_cvec_f64* blocks, size_t n,
                                                                 datamunge_stats_HypothesisTestResult* out);

/** @brief Cochran's Q test of matched binary outcomes (the Friedman statistic of 0/1 rows).
 *  @param blocks One view per row of 0/1 outcomes.  @param n Number of rows.
 *  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Cochran Q: outcomes must be binary", then the
 *          Friedman errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cochran_q_test(const datamunge_cvec_i32* blocks, size_t n,
                                                                datamunge_stats_HypothesisTestResult* out);

/** @brief Exact McNemar test from the discordant counts.
 *  @param first_only Successes only in the first condition.  @param second_only Only in the second.
 *  @param alternative Tail.  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (alternative check, "McNemar: discordant count
 *          overflows"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_mcnemar_test(size_t first_only, size_t second_only,
                                                              datamunge_stats_Alternative alternative,
                                                              datamunge_stats_HypothesisTestResult* out);

/** @brief Exact McNemar test from paired 0/1 observations.
 *  @param first First-condition outcomes.  @param n_first Their count.
 *  @param second Second-condition outcomes.  @param n_second Their count.
 *  @param alternative Tail.  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("McNemar: need nonempty paired observations",
 *          "McNemar: outcomes must be binary", the count-form errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_mcnemar_test_paired(const int* first, size_t n_first,
                                                                     const int* second, size_t n_second,
                                                                     datamunge_stats_Alternative alternative,
                                                                     datamunge_stats_HypothesisTestResult* out);

/** @brief Cochran-Mantel-Haenszel test of stratified 2x2 tables.
 *  @param strata 4 * @p n counts, each table row-major as a, b, c, d.  @param n Number of tables.
 *  @param correct Nonzero for the 0.5 continuity correction.
 *  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Mantel-Haenszel: no informative strata");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_mantel_haenszel_test(const size_t* strata, size_t n, int correct,
                                                                      datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CLASSICAL_TESTS_H */
