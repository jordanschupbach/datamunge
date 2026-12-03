/** @file signed_reversals.h
 *  @brief Exact sorting by signed reversals (breadth-first search) with breakpoints and BFS work.
 *
 *  States are signed permutations of 1..n as n ints; a reversal (i, j) reverses and negates the
 *  inclusive zero-based interval [i, j].
 *
 *  C++: datamunge/algorithms/signed_reversals.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SIGNED_REVERSALS_H
#define DATAMUNGE_ALGORITHMS_SIGNED_REVERSALS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One inclusive zero-based reversal; {-1, -1} at the root. */
typedef struct datamunge_algorithms_SignedReversal {
  int first; /**< First index. */
  int last;  /**< Last index. */
} datamunge_algorithms_SignedReversal;

/** @brief Size and work policies; zero disables a cap. */
typedef struct datamunge_algorithms_SignedReversalOptions {
  size_t max_genes;  /**< Gene count (default 8). */
  size_t max_states; /**< Distinct visited states including the root (default 1000000). */
  size_t max_edges;  /**< Generated reversal neighbors (default 20000000). */
} datamunge_algorithms_SignedReversalOptions;

/** @brief One state of the selected predecessor chain; its permutation is row k of path_permutations. */
typedef struct datamunge_algorithms_SignedReversalState {
  int breakpoints;                              /**< Framed nonconsecutive adjacencies. */
  datamunge_algorithms_SignedReversal reversal; /**< Producing reversal; {-1, -1} at the root. */
} datamunge_algorithms_SignedReversalState;

/** @brief BFS work at one depth. */
typedef struct datamunge_algorithms_SignedReversalLayer {
  int depth;         /**< Expansion depth. */
  size_t expanded;   /**< Dequeued states at this depth. */
  size_t generated;  /**< Tested neighbors at this depth. */
  size_t discovered; /**< New states found (at depth + 1). */
} datamunge_algorithms_SignedReversalLayer;

/** @brief Distance, selected reversals, work and optional path. Release with datamunge_algorithms_SignedReversalRun_free(). */
typedef struct datamunge_algorithms_SignedReversalRun {
  int distance;                                       /**< Minimum reversal count. */
  datamunge_algorithms_SignedReversal* reversals;     /**< Selected reversals in order. */
  size_t reversals_size;                              /**< Number of reversals (= distance). */
  size_t states;                                      /**< Visited unique states. */
  size_t generated;                                   /**< Neighbor transformations attempted. */
  datamunge_algorithms_SignedReversalState* path;     /**< Root-to-identity chain (trace only), else NULL. */
  size_t path_size;                                   /**< Chain length. */
  int* path_permutations;                             /**< path_size rows of genes ints. */
  size_t genes;                                       /**< Gene count n. */
  datamunge_algorithms_SignedReversalLayer* layers;   /**< Per-depth work. */
  size_t layers_size;                                 /**< Number of layers. */
} datamunge_algorithms_SignedReversalRun;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SignedReversalOptions datamunge_algorithms_SignedReversalOptions_default(void) {
  datamunge_algorithms_SignedReversalOptions o;
  o.max_genes = 8;
  o.max_states = 1000000;
  o.max_edges = 20000000;
  return o;
}

/** @brief Sorts a signed permutation to the identity by the fewest reversals (BFS).
 *  @param start Signed permutation of 1..n.
 *  @param n Gene count.
 *  @param options Policies.
 *  @param capture Nonzero to record the selected chain.
 *  @param out Receives the run; release with datamunge_algorithms_SignedReversalRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("reversal: permutation"); DATAMUNGE_LENGTH_ERROR
 *          ("reversal: genes", "reversal: indices", "reversal: edges", "reversal: states"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_signed_reversal_run(const int* start, size_t n,
                                                                          datamunge_algorithms_SignedReversalOptions options,
                                                                          int capture,
                                                                          datamunge_algorithms_SignedReversalRun* out);

/** @brief Releases a run's arrays (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SignedReversalRun_free(datamunge_algorithms_SignedReversalRun* run);

/** @brief Framed breakpoints of a valid signed permutation.
 *  @param perm Signed permutation of 1..n.
 *  @param n Gene count.
 *  @param out Receives the count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_signed_breakpoints(const int* perm, size_t n, int* out);

/** @brief Applies the reversal [first, last] in place after validation.
 *  @param perm Signed permutation of 1..n (modified).
 *  @param n Gene count.
 *  @param first First index.
 *  @param last Last index.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("reversal: permutation", "reversal: interval");
 *          DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_signed_apply_reversal(int* perm, size_t n, int first, int last);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SIGNED_REVERSALS_H */
