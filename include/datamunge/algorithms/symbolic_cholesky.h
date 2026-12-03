/** @file symbolic_cholesky.h
 *  @brief Symbolic Cholesky factorization: eliminate the vertices of a symmetric sparsity graph in
 *         natural order, joining every pair of higher neighbours of each eliminated vertex (fill),
 *         and report the structural lower factor rows, the fill edges, work counters and an
 *         optional per-column record.
 *
 *  Adjacency input is a row view (one pointer and one length per vertex); lower rows and grid
 *  adjacency are returned in compressed form (offsets plus values).
 *
 *  C++: datamunge/algorithms/symbolic_cholesky.hpp wraps this API (datamunge::algorithms::symbolic_cholesky_run,
 *  symbolic_cholesky_trace, symbolic_cholesky, symbolic_cholesky_grid).
 *
 *  Reference: D. J. Rose (1972), A Graph-Theoretic Study of the Numerical Solution of Sparse
 *  Positive Definite Systems of Linear Equations, in Graph Theory and Computing.
 */
#ifndef DATAMUNGE_ALGORITHMS_SYMBOLIC_CHOLESKY_H
#define DATAMUNGE_ALGORITHMS_SYMBOLIC_CHOLESKY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A borrowed adjacency list (rows[i] has sizes[i] neighbours). */
typedef struct datamunge_algorithms_SymbolicCholeskyAdjacency {
  const int* const* rows; /**< Neighbour lists. */
  const size_t* sizes;    /**< List lengths. */
  size_t count;           /**< Number of vertices. */
} datamunge_algorithms_SymbolicCholeskyAdjacency;

/** @brief Geometry, work and history limits (zero disables a limit). */
typedef struct datamunge_algorithms_SymbolicCholeskyOptions {
  size_t max_vertices;       /**< Input vertices (default 1000000). */
  size_t max_edges;          /**< Normalized input edges plus fill edges (default 2000000). */
  size_t max_pair_tests;     /**< Higher-neighbour pair attempts (default 20000000). */
  size_t max_history_values; /**< Per column 1 + higher neighbours + 2 * new fill edges (default 1000000). */
} datamunge_algorithms_SymbolicCholeskyOptions;

/** @brief One undirected fill edge (u < v). */
typedef struct datamunge_algorithms_SymbolicCholeskyEdge {
  int u; /**< Smaller endpoint. */
  int v; /**< Larger endpoint. */
} datamunge_algorithms_SymbolicCholeskyEdge;

/** @brief One eliminated column (ranges index the run's higher and fill arrays). */
typedef struct datamunge_algorithms_SymbolicCholeskyStep {
  int column;              /**< Eliminated vertex. */
  size_t higher_begin;     /**< First entry of its ascending higher neighbours in step_higher. */
  size_t higher_count;     /**< Number of higher neighbours. */
  size_t fill_begin;       /**< First of its new edges in fill. */
  size_t fill_count;       /**< Number of new edges. */
  size_t cumulative_pairs; /**< Pair attempts so far. */
} datamunge_algorithms_SymbolicCholeskyStep;

/** @brief Factor structure, counters and history. Release with datamunge_algorithms_SymbolicCholeskyRun_free(). */
typedef struct datamunge_algorithms_SymbolicCholeskyRun {
  size_t* lower_offsets; /**< count + 1 offsets into lower_values. */
  int* lower_values;     /**< Row i: ascending columns j < i of the factor. */
  size_t vertex_count;   /**< Number of rows. */
  datamunge_algorithms_SymbolicCholeskyEdge* fill; /**< New edges in producing order. */
  size_t fill_count;     /**< Number of fill edges. */
  size_t input_edges;    /**< Normalized undirected input edges (loops ignored). */
  size_t pair_tests;     /**< Pair attempts. */
  size_t factor_entries; /**< Off-diagonal factor entries. */
  datamunge_algorithms_SymbolicCholeskyStep* steps; /**< Columns (trace only). */
  size_t step_count;     /**< Number of steps. */
  int* step_higher;      /**< Storage of the steps' higher neighbours. */
} datamunge_algorithms_SymbolicCholeskyRun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_SymbolicCholeskyOptions datamunge_algorithms_SymbolicCholeskyOptions_default(void);

/** @brief Eliminates in natural order; neighbour lists are symmetrized and duplicates/loops ignored.
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("symbolic Cholesky neighbor"); DATAMUNGE_LENGTH_ERROR
 *          ("symbolic Cholesky vertices", "symbolic Cholesky edges", "symbolic Cholesky pair work");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_symbolic_cholesky_run(
    datamunge_algorithms_SymbolicCholeskyAdjacency adjacency,
    const datamunge_algorithms_SymbolicCholeskyOptions* options, datamunge_algorithms_SymbolicCholeskyRun* out);

/** @brief As datamunge_algorithms_symbolic_cholesky_run(), also recording every column
 *         (additional DATAMUNGE_LENGTH_ERROR "symbolic Cholesky history capacity", "symbolic Cholesky history"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_symbolic_cholesky_trace(
    datamunge_algorithms_SymbolicCholeskyAdjacency adjacency,
    const datamunge_algorithms_SymbolicCholeskyOptions* options, datamunge_algorithms_SymbolicCholeskyRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_SymbolicCholeskyRun_free(datamunge_algorithms_SymbolicCholeskyRun* run);

/** @brief Adjacency of the side x side 4-neighbour grid (vertex row * side + col).
 *  @param side At most 1000.
 *  @param offsets Receives side*side + 1 offsets (release with datamunge_free()).
 *  @param values Receives the neighbours (release with datamunge_free(); may be NULL when empty).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("symbolic grid side"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_symbolic_cholesky_grid(size_t side, size_t** offsets,
                                                                             int** values);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SYMBOLIC_CHOLESKY_H */
