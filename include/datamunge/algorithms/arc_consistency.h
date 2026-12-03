/** @file arc_consistency.h
 *  @brief AC-3 arc-consistency propagation for binary constraint-satisfaction problems.
 *
 *  Domains are passed in compressed form: variable v owns values[offsets[v] .. offsets[v+1]).
 *  The worklist holds each arc at most once; when revising (i, j) shrinks i, every arc (k, i)
 *  with k != j is re-queued.
 *
 *  C++: datamunge/algorithms/arc_consistency.hpp wraps this API (datamunge::algorithms::ac3).
 *
 *  Reference: Mackworth (1977), Consistency in networks of relations, Artificial Intelligence 8.
 */
#ifndef DATAMUNGE_ALGORITHMS_ARC_CONSISTENCY_H
#define DATAMUNGE_ALGORITHMS_ARC_CONSISTENCY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Constraint predicate: *out = whether value a of variable i is consistent with value
 *         b of variable j. A non-OK status stops AC-3 and is returned. */
typedef datamunge_status (*datamunge_algorithms_Ac3Compatible)(int i, int a, int j, int b, void* user, bool* out);

/** @brief A directed constraint arc (i, j). */
typedef struct datamunge_algorithms_Ac3Arc {
  int i; /**< Variable whose domain is revised. */
  int j; /**< Variable providing support. */
} datamunge_algorithms_Ac3Arc;

/** @brief AC-3 result. Release with datamunge_algorithms_Ac3Result_free(). */
typedef struct datamunge_algorithms_Ac3Result {
  int* values;              /**< Surviving values, variable-major. */
  size_t* offsets;          /**< variable_count + 1 offsets into values. */
  size_t variable_count;    /**< Number of variables. */
  bool consistent;          /**< false if some domain became empty. */
  long long revisions;      /**< Arcs taken off the worklist and revised. */
  long long removals;       /**< Values deleted in total. */
  long long checks;         /**< Calls of the predicate. */
  long long* candidates;    /**< Total domain size initially and after every shrinking revision. */
  size_t candidate_count;   /**< Length of candidates. */
} datamunge_algorithms_Ac3Result;

/** @brief Runs AC-3.
 *  @param values Initial domain values, variable-major.
 *  @param offsets variable_count + 1 nondecreasing offsets into values.
 *  @param variable_count Number of variables.
 *  @param arcs Directed arcs.
 *  @param arc_count Number of arcs.
 *  @param compatible The constraint predicate.
 *  @param user Passed to @p compatible.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("ac3: arc variable out of range");
 *          DATAMUNGE_NO_MEMORY; or the predicate's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ac3(const int* values, const size_t* offsets, size_t variable_count,
                                                          const datamunge_algorithms_Ac3Arc* arcs, size_t arc_count,
                                                          datamunge_algorithms_Ac3Compatible compatible, void* user,
                                                          datamunge_algorithms_Ac3Result* out);

/** @brief Releases a result's arrays and zeroes it (NULL is accepted).  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_Ac3Result_free(datamunge_algorithms_Ac3Result* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ARC_CONSISTENCY_H */
