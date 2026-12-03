/** @file floyd_warshall.h
 *  @brief Floyd-Warshall all-pairs shortest paths with work counts, stage snapshots, negative-cycle
 *         classification and bounded path reconstruction.
 *
 *  The strict k/i/j recurrence runs in place on n x n row-major distance and next-hop matrices;
 *  unreachable pairs hold +infinity and DATAMUNGE_ALGORITHMS_NO_VERTEX. Queries take a borrowed
 *  (possibly malformed) matrix view and validate it.
 *
 *  C++: datamunge/algorithms/floyd_warshall.hpp wraps this API.
 *
 *  References: Floyd (1962), Algorithm 97: Shortest Path, CACM 5(6); Warshall (1962), A theorem
 *  on Boolean matrices, JACM 9(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_H
#define DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief No-next-hop sentinel (SIZE_MAX). */
#define DATAMUNGE_ALGORITHMS_NO_VERTEX ((size_t)-1)
/** @brief Number of edges of datamunge_algorithms_floyd_warshall_example_edges(). */
#define DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_EXAMPLE_EDGES 9

/** @brief One directed weighted edge. */
typedef struct datamunge_algorithms_FloydWarshallEdge {
  size_t from;   /**< Source vertex. */
  size_t to;     /**< Destination vertex. */
  double weight; /**< Finite weight. */
} datamunge_algorithms_FloydWarshallEdge;

/** @brief Owned n x n matrices. Release with datamunge_algorithms_AllPairsShortestPaths_free(). */
typedef struct datamunge_algorithms_AllPairsShortestPaths {
  size_t n;                /**< Vertex count. */
  double* distance;        /**< Row-major distances (+infinity when unreachable). */
  size_t* next;            /**< Row-major first hops (DATAMUNGE_ALGORITHMS_NO_VERTEX when none). */
  bool has_negative_cycle; /**< Whether some diagonal entry is negative. */
} datamunge_algorithms_AllPairsShortestPaths;

/** @brief Borrowed distance/next matrices given as rows (validated by the query functions). */
typedef struct datamunge_algorithms_FloydWarshallMatrices {
  const double* const* distance;  /**< Distance rows. */
  const size_t* distance_widths;  /**< Width of each distance row. */
  size_t distance_rows;           /**< Number of distance rows. */
  const size_t* const* next;      /**< Next-hop rows. */
  const size_t* next_widths;      /**< Width of each next-hop row. */
  size_t next_rows;               /**< Number of next-hop rows. */
} datamunge_algorithms_FloydWarshallMatrices;

/** @brief Seeding, guarded sweep and diagonal-scan counts. */
typedef struct datamunge_algorithms_FloydWarshallWork {
  size_t vertices;          /**< Vertex count. */
  size_t edges;             /**< Input edges. */
  size_t matrix_cells;      /**< n * n. */
  size_t seed_improvements; /**< Strict seeding improvements. */
  size_t row_checks;        /**< Outer row guards. */
  size_t skipped_rows;      /**< Rows with distance[i][k] infinite. */
  size_t column_checks;     /**< Inner column guards. */
  size_t skipped_columns;   /**< Columns with distance[k][j] infinite. */
  size_t candidates;        /**< Finite candidate sums. */
  size_t relaxations;       /**< Strict sweep improvements. */
  size_t diagonal_checks;   /**< Final diagonal tests. */
} datamunge_algorithms_FloydWarshallWork;

/** @brief One strict improvement. */
typedef struct datamunge_algorithms_FloydWarshallRelaxation {
  size_t k;             /**< Intermediate vertex. */
  size_t from;          /**< Source row. */
  size_t to;            /**< Destination column. */
  double previous;      /**< Replaced distance. */
  double left;          /**< distance[from][k]. */
  double right;         /**< distance[k][to]. */
  double candidate;     /**< left + right. */
  size_t previous_next; /**< Replaced first hop. */
  size_t next;          /**< New first hop. */
} datamunge_algorithms_FloydWarshallRelaxation;

/** @brief Graph, result, stage snapshots and improvements. Release with datamunge_algorithms_FloydWarshallTrace_free(). */
typedef struct datamunge_algorithms_FloydWarshallTrace {
  datamunge_algorithms_FloydWarshallEdge* edges;      /**< Copy of the input edges. */
  size_t edge_count;                                  /**< Number of edges. */
  datamunge_algorithms_AllPairsShortestPaths result;  /**< Final matrices. */
  datamunge_algorithms_FloydWarshallWork work;        /**< Work counts. */
  double* stage_distance; /**< (n + 1) snapshots of the n x n distances; stage s holds s admitted vertices. */
  size_t* stage_next;     /**< (n + 1) snapshots of the n x n next hops. */
  size_t stage_count;     /**< n + 1. */
  datamunge_algorithms_FloydWarshallRelaxation* relaxations; /**< Improvements in execution order. */
  size_t relaxation_count;                                   /**< Number of improvements. */
} datamunge_algorithms_FloydWarshallTrace;

/** @brief Pair classification after the negative-cycle reachability test. */
typedef enum datamunge_algorithms_FloydWarshallPairStatus {
  DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_FINITE = 0,      /**< Reachable and unaffected by a negative cycle. */
  DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_UNREACHABLE = 1, /**< Infinite and not connected through a negative cycle. */
  DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_UNBOUNDED = 2    /**< Connected through a negative-cycle vertex. */
} datamunge_algorithms_FloydWarshallPairStatus;

/** @brief Releases the matrices of @p r and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_AllPairsShortestPaths_free(datamunge_algorithms_AllPairsShortestPaths* r);
/** @brief Releases the arrays of @p t and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FloydWarshallTrace_free(datamunge_algorithms_FloydWarshallTrace* t);

/** @brief All-pairs distances and next hops with work counts (@p work may be NULL).
 *  @return DATAMUNGE_INVALID_ARGUMENT on an endpoint >= n or nonfinite weight; DATAMUNGE_LENGTH_ERROR;
 *          DATAMUNGE_OVERFLOW on a nonfinite candidate sum; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_floyd_warshall_work(
    size_t n, const datamunge_algorithms_FloydWarshallEdge* edges, size_t edge_count,
    datamunge_algorithms_AllPairsShortestPaths* result, datamunge_algorithms_FloydWarshallWork* work);

/** @brief Upper entry bound of a full trace: E + M + (n + 1)(1 + M) + n^3 with M = 2n + 2n^2.
 *  @return DATAMUNGE_LENGTH_ERROR on overflow. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_floyd_warshall_trace_entries(size_t n, size_t edge_count,
                                                                                   size_t* out);

/** @brief Runs and records stage snapshots and improvements (max_entries 0 disables the bound check).
 *  @return As datamunge_algorithms_floyd_warshall_work(), or DATAMUNGE_LENGTH_ERROR over the cap. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_floyd_warshall_trace(
    size_t n, const datamunge_algorithms_FloydWarshallEdge* edges, size_t edge_count, size_t max_entries,
    datamunge_algorithms_FloydWarshallTrace* out);

/** @brief Classifies pair (i, j).
 *  @return DATAMUNGE_INVALID_ARGUMENT on malformed matrices or endpoints. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_floyd_warshall_pair_status(
    datamunge_algorithms_FloydWarshallMatrices m, size_t i, size_t j,
    datamunge_algorithms_FloydWarshallPairStatus* out);

/** @brief n x n mask (row-major bytes, library-allocated; NULL when n = 0) of negative-cycle pairs.
 *  @return DATAMUNGE_INVALID_ARGUMENT on malformed matrices; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_floyd_warshall_unbounded_pairs(
    datamunge_algorithms_FloydWarshallMatrices m, uint8_t** mask, size_t* n);

/** @brief Vertex path from i to j (library-allocated; empty when unreachable or hop-less).
 *  @return DATAMUNGE_INVALID_ARGUMENT on malformed matrices, endpoints or a cyclic hop chain;
 *          DATAMUNGE_DOMAIN_ERROR for a negative-cycle unbounded pair; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_reconstruct_path(datamunge_algorithms_FloydWarshallMatrices m,
                                                                       size_t i, size_t j, size_t** path,
                                                                       size_t* count);

/** @brief Writes the nine-edge five-vertex report graph into @p out. */
DATAMUNGE_C_API void datamunge_algorithms_floyd_warshall_example_edges(datamunge_algorithms_FloydWarshallEdge* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_H */
