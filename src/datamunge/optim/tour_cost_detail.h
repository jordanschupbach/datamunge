/** @file tour_cost_detail.h
 *  @brief Private: validation and length of symmetric tours, shared by the tour optimizers.
 *
 *  C++: tour_cost_detail.hpp (datamunge::optim::detail::validate_tour_costs, tour_cost) wraps
 *  this API. Distance matrices are passed as row pointers with their lengths. Not installed;
 *  include with a path relative to src/datamunge/optim/.
 */
#ifndef DATAMUNGE_OPTIM_TOUR_COST_DETAIL_H
#define DATAMUNGE_OPTIM_TOUR_COST_DETAIL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Validates a complete symmetric cost matrix and returns its smallest edge cost.
 *  @param distances Row pointers of an n x n matrix.  @param sizes Row lengths.
 *  @param n Number of cities, at least three.
 *  @param minimum Receives the smallest positive off-diagonal cost (long double).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("Tour costs require at least three
 *          cities", "Distances must be a square matrix", "Distance diagonal must be zero",
 *          "Distances must be positive, symmetric and finite for a tour"; costs times n must stay
 *          within double range). */
datamunge_status datamunge_optim_detail_validate_tour_costs(const double* const* distances,
                                                            const size_t* sizes, size_t n,
                                                            long double* minimum);

/** @brief Length of a closed tour, summed in long double starting with the closing edge.
 *  @param distances Row pointers of a valid cost matrix.
 *  @param tour City identifiers (a nonempty permutation).  @param size Tour length, at least 1. */
long double datamunge_optim_detail_tour_cost(const double* const* distances, const size_t* tour, size_t size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_TOUR_COST_DETAIL_H */
