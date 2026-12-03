/** @file path_common.h
 *  @brief Constants shared by the single-source shortest-path algorithms.
 *
 *  C++: datamunge/algorithms/path_common.hpp (kNoPredecessor) holds the same value; the C ports
 *  of the shortest-path units (Dijkstra, Bellman-Ford, ...) use this macro.
 */
#ifndef DATAMUNGE_ALGORITHMS_PATH_COMMON_H
#define DATAMUNGE_ALGORITHMS_PATH_COMMON_H

#include <datamunge/base/export.h>
#include <stddef.h>

/** @brief Sentinel marking "no predecessor" in a shortest-path predecessor array (SIZE_MAX). */
#define DATAMUNGE_ALGORITHMS_NO_PREDECESSOR ((size_t)-1)

#endif /* DATAMUNGE_ALGORITHMS_PATH_COMMON_H */
