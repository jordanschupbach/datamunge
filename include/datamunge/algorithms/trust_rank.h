/** @file trust_rank.h
 *  @brief TrustRank: personalized PageRank teleporting to a seed set, with iterate histories.
 *
 *  C++: datamunge/algorithms/trust_rank.hpp wraps this API.
 *
 *  Reference: Gyongyi, Garcia-Molina and Pedersen, Combating Web Spam with TrustRank (VLDB 2004).
 */
#ifndef DATAMUNGE_ALGORITHMS_TRUST_RANK_H
#define DATAMUNGE_ALGORITHMS_TRUST_RANK_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Ranks, teleport vector and iteration history.
 *  Release with datamunge_algorithms_TrustRankWork_free(). */
typedef struct datamunge_algorithms_TrustRankWork {
  size_t n;              /**< Vertex count (length of rank, teleport and each iterate). */
  double* rank;          /**< Last iterate. */
  double* teleport;      /**< Normalized seed multiplicities. */
  double* iterates;      /**< iterate_count row-major iterates of n values (initial first). */
  size_t iterate_count;  /**< Number of stored iterates (at most max_records). */
  double* deltas;        /**< L1 successive-iterate differences, one per iteration. */
  size_t iterations;     /**< Completed updates (length of deltas). */
  size_t edge_visits;    /**< Directed edge contributions. */
  int converged;         /**< Nonzero when the last delta fell below tolerance. */
} datamunge_algorithms_TrustRankWork;

/** @brief Power iteration with dangling mass and teleport sent to the seeds.
 *  @param n Vertex count, 1..1000000.
 *  @param edges Interleaved directed pairs (u0, v0, u1, v1, ...), at most 10000000 pairs.
 *  @param edge_count Number of pairs.
 *  @param seeds Seed vertices (multiplicity counts), nonempty.  @param seed_count Number of seeds.
 *  @param damping In [0, 1).  @param tolerance Positive finite L1 tolerance.
 *  @param max_iterations Iteration cap.  @param max_records Stored-iterate cap (0 stores none).
 *  @param out Receives the work; release with datamunge_algorithms_TrustRankWork_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("trust_rank: parameters", "trust_rank: edge",
 *          "trust_rank: seed"); DATAMUNGE_LENGTH_ERROR ("trust_rank: budget"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_trust_rank_work(size_t n, const size_t* edges, size_t edge_count,
                                                                      const size_t* seeds, size_t seed_count,
                                                                      double damping, double tolerance,
                                                                      size_t max_iterations, size_t max_records,
                                                                      datamunge_algorithms_TrustRankWork* out);

/** @brief Releases the arrays (NULL is accepted) and zeroes the record.
 *  @param work The work. */
DATAMUNGE_C_API void datamunge_algorithms_TrustRankWork_free(datamunge_algorithms_TrustRankWork* work);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TRUST_RANK_H */
