/** @file subsample_detail.h
 *  @brief Private: uniform sampling of rows without replacement, shared by statistical estimators.
 *
 *  C++: src/datamunge/stats/subsample_detail.hpp wraps this (adapting a std::mt19937_64 to a
 *  datamunge_random_Source, so the engine's stream is unchanged).
 */
#ifndef DATAMUNGE_STATS_SUBSAMPLE_DETAIL_H
#define DATAMUNGE_STATS_SUBSAMPLE_DETAIL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Uniformly selects @p size of the rows 0..count-1 without replacement.
 *
 *  Fills indices with 0..count-1; unless size == count, a partial Fisher-Yates shuffle with
 *  datamunge_random_uniform_u64() moves the selection to the front, which is then sorted
 *  ascending (input row order).
 *  @param indices Buffer of @p count entries.  @param count Number of rows.
 *  @param size Rows to select (at most count).  @param source Random source.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (size > count) or the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_subsample_draw_rows(size_t* indices, size_t count, size_t size,
                                                                     datamunge_random_Source* source);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SUBSAMPLE_DETAIL_H */
