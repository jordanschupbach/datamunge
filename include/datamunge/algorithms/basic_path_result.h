/** @file basic_path_result.h
 *  @brief Shared owned result of the simple path-search producers.
 *
 *  C++: datamunge/algorithms/basic_path_result.hpp (BasicPathResult) holds the same fields;
 *  the C ports of brute_force_search, depth_first_search and iterative_deepening_dfs use it.
 */
#ifndef DATAMUNGE_ALGORITHMS_BASIC_PATH_RESULT_H
#define DATAMUNGE_ALGORITHMS_BASIC_PATH_RESULT_H

#include <datamunge/base/alloc.h>
#include <datamunge/base/export.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Selected vertex path, producer-specific visit counter and success flag. The path is
 *         library-allocated; release it with datamunge_algorithms_BasicPathResult_free(). */
typedef struct datamunge_algorithms_BasicPathResult {
  size_t* path;      /**< Start-to-goal vertex sequence, or NULL on failure. */
  size_t path_size;  /**< Number of vertices in path. */
  size_t expanded;   /**< Producer-specific state-entry count. */
  bool found;        /**< Whether a permitted path to the goal was found. */
} datamunge_algorithms_BasicPathResult;

/** @brief Releases a result's path and zeroes it (NULL is accepted).
 *  @param result The result. */
DATAMUNGE_C_INLINE void datamunge_algorithms_BasicPathResult_free(datamunge_algorithms_BasicPathResult* result) {
  if (!result) return;
  datamunge_free(result->path);
  result->path = NULL;
  result->path_size = 0;
  result->expanded = 0;
  result->found = false;
}

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BASIC_PATH_RESULT_H */
