/** @file table_symmetry.h
 *  @brief Homogeneity of stratified odds ratios and symmetry of matched categorical tables.
 */
#ifndef DATAMUNGE_STATS_TABLE_SYMMETRY_H
#define DATAMUNGE_STATS_TABLE_SYMMETRY_H

#include <datamunge/base/view.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Tests whether independent 2 × 2 strata share a common odds ratio.
 *  Fits each informative stratum at the pooled Mantel–Haenszel odds ratio
 *  and its fixed observed margins.
 *  @param strata Array of borrowed row-major (a, b, c, d) count vectors.
 *  @param n Number of strata, including any with fixed counts given their margins.
 *  @param tarone Whether to subtract the pooled score component.
 *  @param out Initialized record, replaced on success. The odds ratio is in estimate1.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid or uninformative
 *          table or boundary pooled odds ratio, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const size_t first[] = {8, 2, 4, 6}, second[] = {5, 3, 2, 6};
 *  const datamunge_cvec_sz strata[] = {datamunge_cvec_sz_of(first, 4), datamunge_cvec_sz_of(second, 4)};
 *  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
 *  datamunge_stats_breslow_day_test(strata, 2, true, &result);
 *  datamunge_stats_HypothesisTestResult_clear(&result);
 *  @endcode
 *  @see datamunge_stats_mantel_haenszel_test
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_breslow_day_test(const datamunge_cvec_sz* strata, size_t n,
    bool tarone, datamunge_stats_HypothesisTestResult* out);

/** @brief Tests equality of the two marginal distributions of a paired count table.
 *  Each connected component of observed transitions contributes its size minus
 *  one degrees of freedom. A diagonal table has zero degrees of freedom and
 *  p-value one.
 *  @param rows Borrowed count rows of a square table.
 *  @param n Number of rows and columns, at least two.
 *  @param out Initialized record, replaced on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid or empty table,
 *          or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const size_t a[] = {9, 6}, b[] = {2, 8};
 *  const datamunge_cvec_sz table[] = {datamunge_cvec_sz_of(a, 2), datamunge_cvec_sz_of(b, 2)};
 *  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
 *  datamunge_stats_stuart_maxwell_test(table, 2, &result);
 *  datamunge_stats_HypothesisTestResult_clear(&result);
 *  @endcode
 *  @see datamunge_stats_bowker_test
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_stuart_maxwell_test(const datamunge_cvec_sz* rows, size_t n,
    datamunge_stats_HypothesisTestResult* out);

/** @brief Tests symmetry of the off-diagonal cells of a paired count table.
 *  Uses one degree of freedom per observed off-diagonal pair. A diagonal
 *  table has zero degrees of freedom and p-value one.
 *  @param rows Borrowed count rows of a square table.
 *  @param n Number of rows and columns, at least two.
 *  @param out Initialized record, replaced on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid or empty table,
 *          or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const size_t a[] = {9, 6}, b[] = {2, 8};
 *  const datamunge_cvec_sz table[] = {datamunge_cvec_sz_of(a, 2), datamunge_cvec_sz_of(b, 2)};
 *  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
 *  datamunge_stats_bowker_test(table, 2, &result);
 *  datamunge_stats_HypothesisTestResult_clear(&result);
 *  @endcode
 *  @see datamunge_stats_stuart_maxwell_test
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_bowker_test(const datamunge_cvec_sz* rows, size_t n,
    datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TABLE_SYMMETRY_H */
