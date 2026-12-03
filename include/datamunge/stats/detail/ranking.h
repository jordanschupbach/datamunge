/** @file ranking.h
 *  @brief Fractional (average) ranks and the tie-correction sum used by rank-based tests.
 *
 *  C++: datamunge/stats/detail/ranking.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_DETAIL_RANKING_H
#define DATAMUNGE_STATS_DETAIL_RANKING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief 1-based rank of each element, ties receiving their average rank.
 *
 *  Ordering is by `<`; NaN values have no defined place in the order (the C++ original left it
 *  unspecified as well).
 *  @param x The values.  @param n Their count.
 *  @param ranks Receives @p n ranks (caller buffer, may not alias @p x).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_rank_with_ties(const double* x, size_t n, double* ranks);

/** @brief Sum over groups of tied values of t^3 - t, t the group size (0 without ties).
 *  @param x The values.  @param n Their count.  @param out Receives the sum.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_tie_correction_sum(const double* x, size_t n, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DETAIL_RANKING_H */
