/** @file tour_result.h
 *  @brief Owned closed-tour result shared by the TSP producers' C APIs.
 *
 *  C++: datamunge/algorithms/tour_result.hpp (TourResult) has the same fields, with the tour
 *  as a std::vector.
 */
#ifndef DATAMUNGE_ALGORITHMS_TOUR_RESULT_H
#define DATAMUNGE_ALGORITHMS_TOUR_RESULT_H

#include <datamunge/base/export.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Library-owned vertex cycle (closing start repeated) and its producer's cost. Release
 *         with datamunge_algorithms_TourResult_free(). */
typedef struct datamunge_algorithms_TourResult {
  size_t* tour;     /**< Vertex order (NULL when empty). */
  size_t tour_size; /**< Number of tour entries. */
  double cost;      /**< Producer's sum along the returned order. */
} datamunge_algorithms_TourResult;

/** @brief Releases a result's tour and zeroes it (NULL is accepted).
 *  @param r The result. */
DATAMUNGE_C_API void datamunge_algorithms_TourResult_free(datamunge_algorithms_TourResult* r);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TOUR_RESULT_H */
