/** @file binary_splitting.h
 *  @brief Exact uint64 exponential-series fractions sum_{k<N} 1/k! by a balanced product tree.
 *
 *  C++: datamunge/algorithms/binary_splitting.hpp wraps this API.
 *
 *  Reference: Brent and Zimmermann, Modern Computer Arithmetic, section 4.9.
 */
#ifndef DATAMUNGE_ALGORITHMS_BINARY_SPLITTING_H
#define DATAMUNGE_ALGORITHMS_BINARY_SPLITTING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Largest term count whose root numerator and denominator fit uint64. */
#define DATAMUNGE_ALGORITHMS_BINARY_SPLITTING_MAX_TERMS 21

/** @brief Exact, possibly unreduced fraction and its double conversion. */
typedef struct datamunge_algorithms_BinSplitResult {
  uint64_t num; /**< Numerator. */
  uint64_t den; /**< Denominator, (terms - 1)!. */
  double value; /**< (double)num / (double)den. */
} datamunge_algorithms_BinSplitResult;

/** @brief One node of the product tree over factor indices [begin, end). */
typedef struct datamunge_algorithms_BinSplitNode {
  int begin;    /**< Inclusive factor index. */
  int end;      /**< Exclusive factor index. */
  uint64_t num; /**< Normalised subtree numerator. */
  uint64_t den; /**< Subtree factor product. */
  int left;     /**< Left child index, or -1 for a leaf. */
  int right;    /**< Right child index, or -1 for a leaf. */
} datamunge_algorithms_BinSplitNode;

/** @brief The fraction and the postorder tree (root last, 2N - 1 nodes). */
typedef struct datamunge_algorithms_BinSplitTrace {
  datamunge_algorithms_BinSplitResult result; /**< Same as the unrecorded call. */
  int terms;                                  /**< Effective term count N. */
  datamunge_algorithms_BinSplitNode nodes[2 * DATAMUNGE_ALGORITHMS_BINARY_SPLITTING_MAX_TERMS - 1]; /**< Nodes. */
  size_t node_count;                          /**< 2N - 1. */
} datamunge_algorithms_BinSplitTrace;

/** @brief sum_{k=0}^{N-1} 1/k! exactly, N = max(1, terms).
 *  @param terms Requested terms (clamped below at 1).
 *  @param out Receives the fraction.
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW ("binary_splitting_e: at most 21 terms fit uint64"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_binary_splitting_e(int terms,
                                                                         datamunge_algorithms_BinSplitResult* out);

/** @brief The same computation, recording the tree.
 *  @param terms Requested terms.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_binary_splitting_e(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_binary_splitting_e_trace(int terms,
                                                                               datamunge_algorithms_BinSplitTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BINARY_SPLITTING_H */
