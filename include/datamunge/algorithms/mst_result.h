/** @file mst_result.h
 *  @brief Shared weighted-edge and minimum-spanning-result types for the C graph APIs.
 *
 *  C++: datamunge/algorithms/mst_result.hpp (WeightedEdge tuple, MinimumSpanningTree) holds the
 *  same data; C producers fill these structs and the C++ wrappers convert them.
 */
#ifndef DATAMUNGE_ALGORITHMS_MST_RESULT_H
#define DATAMUNGE_ALGORITHMS_MST_RESULT_H

#include <datamunge/base/export.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Edge endpoints and weight (C++ std::tuple<size_t, size_t, double>). */
typedef struct datamunge_algorithms_WeightedEdge {
  size_t u;      /**< First endpoint. */
  size_t v;      /**< Second endpoint. */
  double weight; /**< Edge weight. */
} datamunge_algorithms_WeightedEdge;

/** @brief Selected edges, total weight and connectivity flag.
 *  A library-produced result owns @c edges; release it with datamunge_free(). */
typedef struct datamunge_algorithms_MinimumSpanningTree {
  datamunge_algorithms_WeightedEdge* edges; /**< Selected edges, producer orientation and order. */
  size_t edge_count;                        /**< Number of selected edges. */
  double total_weight;                      /**< Sum of selected weights. */
  bool is_connected;                        /**< Whether the whole input graph was reached. */
} datamunge_algorithms_MinimumSpanningTree;

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MST_RESULT_H */
