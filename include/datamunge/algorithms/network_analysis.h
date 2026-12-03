/** @file network_analysis.h
 *  @brief The PageRank linear system (I - alpha P^T) x = (1 - alpha)/n 1 in compressed sparse
 *         row form, with its transpose.
 *
 *  P_uv = 1/outdeg(u) for each edge u -> v, repeated edges counting with multiplicity. Entries
 *  are assembled in COO form (identity first, then one entry per edge), compressed with
 *  datamunge_linalg_coo_compress_f64() (sorted, duplicates summed, zeros dropped) and converted
 *  to CSR.
 *
 *  C++: datamunge/algorithms/network_analysis.hpp (page_rank_system) wraps this API; trust_rank
 *  wraps datamunge_algorithms_trust_rank_work() (trust_rank.h).
 *
 *  Reference: Langville and Meyer (2006), Google's PageRank and Beyond, Chapter 7.
 */
#ifndef DATAMUNGE_ALGORITHMS_NETWORK_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_NETWORK_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One owned CSR matrix of doubles. */
typedef struct datamunge_algorithms_PageRankCSR {
  size_t* row_ptr; /**< n + 1 row offsets. */
  size_t* col_idx; /**< nnz column indices. */
  double* values;  /**< nnz values. */
  size_t nnz;      /**< Stored entries. */
} datamunge_algorithms_PageRankCSR;

/** @brief The system and its transpose (both n x n). Release with datamunge_algorithms_PageRankSystem_free(). */
typedef struct datamunge_algorithms_PageRankSystem {
  size_t n;                                   /**< Vertex count. */
  datamunge_algorithms_PageRankCSR matrix;    /**< A = I - alpha P^T. */
  datamunge_algorithms_PageRankCSR transpose; /**< A^T = I - alpha P. */
  double* rhs;                                /**< b = (1 - alpha)/n 1 (n values). */
} datamunge_algorithms_PageRankSystem;

/** @brief Releases a system and zeroes it (NULL is ignored). @param s The system. */
DATAMUNGE_C_API void datamunge_algorithms_PageRankSystem_free(datamunge_algorithms_PageRankSystem* s);

/** @brief Builds the PageRank system.
 *  @param n Vertex count.
 *  @param edges 2 * edge_count endpoints (u0, v0, u1, v1, ...).  @param edge_count Edges.
 *  @param damping alpha in [0, 1).
 *  @param out Receives the system (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("network analysis: endpoint out of range",
 *          "page_rank_system: damping must be in [0, 1)", "page_rank_system: every vertex needs an
 *          out-edge"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_page_rank_system(size_t n, const size_t* edges, size_t edge_count,
                                                                       double damping,
                                                                       datamunge_algorithms_PageRankSystem* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NETWORK_ANALYSIS_H */
