/** @file differential_evolution_detail.h
 *  @brief Private: sampling primitives shared by the differential-evolution family.
 *
 *  C++: src/datamunge/optim/differential_evolution_detail.hpp wraps this (adapting a
 *  std::mt19937_64 to a datamunge_random_Source, so the engine's stream is unchanged).
 */
#ifndef DATAMUNGE_OPTIM_DIFFERENTIAL_EVOLUTION_DETAIL_H
#define DATAMUNGE_OPTIM_DIFFERENTIAL_EVOLUTION_DETAIL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Rejection-samples @p count distinct population indices other than @p exclude.
 *
 *  Draws datamunge_random_uniform_u64(0, population_size - 1) until each new index differs from
 *  @p exclude and from the earlier picks.
 *  @param population_size Population size (count + 1 or more).  @param exclude Index to skip.
 *  @param count Indices to draw, at most 5.  @param out Receives 5 entries; unused ones are 0.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (count > 5 or too small a population) or the
 *          source's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_random_distinct_indices(datamunge_random_Source* source,
                                                                         size_t population_size, size_t exclude,
                                                                         size_t count, size_t out[5]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_DIFFERENTIAL_EVOLUTION_DETAIL_H */
