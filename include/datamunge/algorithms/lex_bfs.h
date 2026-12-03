/** @file lex_bfs.h
 *  @brief Lexicographic breadth-first search by ordered partition refinement on a dense matrix,
 *         and a perfect-elimination-order checker.
 *
 *  Graphs are given in compressed rows: row u's entries are targets[row_offsets[u] ..
 *  row_offsets[u + 1]) (asymmetric entries, loops and duplicates allowed; the graph is
 *  symmetrized and loops dropped).
 *
 *  C++: datamunge/algorithms/lex_bfs.hpp wraps this API (datamunge::algorithms::lex_bfs,
 *  lex_bfs_analyze, lex_bfs_trace, check_perfect_elimination_order).
 *
 *  Reference: D. J. Rose, R. E. Tarjan and G. S. Lueker (1976), Algorithmic aspects of vertex
 *  elimination on graphs, SIAM Journal on Computing 5(2), 266-283.
 */
#ifndef DATAMUNGE_ALGORITHMS_LEX_BFS_H
#define DATAMUNGE_ALGORITHMS_LEX_BFS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work counters. */
typedef struct datamunge_algorithms_LexBFSWork {
  size_t matrix_cells;      /**< Dense cells, n n. */
  size_t adjacency_entries; /**< Input entries scanned. */
  size_t emitted;           /**< Output vertices. */
  size_t blocks_scanned;    /**< Nonempty remaining blocks scanned. */
  size_t neighbor_tests;    /**< Classified vertices, n (n - 1) / 2. */
} datamunge_algorithms_LexBFSWork;

/** @brief One membership decision. */
typedef struct datamunge_algorithms_LexBFSClassification {
  size_t step;   /**< Emission step. */
  size_t block;  /**< Remaining block index. */
  int selected;  /**< Selected vertex. */
  int vertex;    /**< Classified vertex. */
  bool neighbor; /**< Whether adjacent to the selected vertex. */
} datamunge_algorithms_LexBFSClassification;

/** @brief One partition: blocks[block_offset .. block_offset + block_count) of the trace. */
typedef struct datamunge_algorithms_LexBFSStage {
  int selected;        /**< Just-selected vertex, -1 for the initial partition. */
  size_t block_offset; /**< First block index. */
  size_t block_count;  /**< Number of blocks. */
} datamunge_algorithms_LexBFSStage;

/** @brief One block: members[member_offset .. member_offset + member_count) of the trace. */
typedef struct datamunge_algorithms_LexBFSBlock {
  size_t member_offset; /**< First member index. */
  size_t member_count;  /**< Number of members. */
} datamunge_algorithms_LexBFSBlock;

/** @brief Complete run. Release with datamunge_algorithms_LexBFSTrace_free(). */
typedef struct datamunge_algorithms_LexBFSTrace {
  unsigned char* matrix;                                      /**< n x n symmetric simple matrix (0/1). */
  size_t n;                                                   /**< Vertices. */
  datamunge_algorithms_LexBFSStage* stages;                   /**< Initial then post-step partitions. */
  size_t stage_count;                                         /**< Number of stages. */
  datamunge_algorithms_LexBFSBlock* blocks;                   /**< All stage blocks. */
  size_t block_count;                                         /**< Number of blocks. */
  int* members;                                               /**< All block members. */
  size_t member_count;                                        /**< Number of members. */
  datamunge_algorithms_LexBFSClassification* classifications; /**< Decisions in order. */
  size_t classification_count;                                /**< Number of decisions. */
  int* order;                                                 /**< Output order (n entries). */
  datamunge_algorithms_LexBFSWork work;                       /**< Counters. */
  size_t captured_entries;                                    /**< Conservative record count. */
} datamunge_algorithms_LexBFSTrace;

/** @brief Perfect-elimination-order check result. */
typedef struct datamunge_algorithms_PerfectEliminationCheck {
  bool valid;            /**< Whether every later-neighbor pair is adjacent. */
  int vertex;            /**< First failing vertex, or -1. */
  int left;              /**< First later nonadjacent neighbor, or -1. */
  int right;             /**< Second later nonadjacent neighbor, or -1. */
  size_t neighbor_pairs; /**< Pairs checked until the first failure. */
} datamunge_algorithms_PerfectEliminationCheck;

/** @brief Lex-BFS order.
 *  @param n Vertex count.
 *  @param row_offsets row_count + 1 offsets into @p targets.
 *  @param row_count Rows (must equal n).
 *  @param targets Entries.
 *  @param order Caller buffer for n vertices.
 *  @param work Optional counters.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Lex-BFS complete graph shape", "Lex-BFS endpoint range");
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lex_bfs_analyze(int n, const size_t* row_offsets,
                                                                      size_t row_count, const int* targets,
                                                                      int* order,
                                                                      datamunge_algorithms_LexBFSWork* work);

/** @brief Lex-BFS with matrix, partitions and decisions recorded.
 *  @param n Vertex count.
 *  @param row_offsets row_count + 1 offsets.
 *  @param row_count Rows (must equal n).
 *  @param targets Entries.
 *  @param max_entries Conservative record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_lex_bfs_analyze(), plus DATAMUNGE_LENGTH_ERROR ("Lex-BFS complete capture
 *          quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lex_bfs_trace(int n, const size_t* row_offsets,
                                                                    size_t row_count, const int* targets,
                                                                    size_t max_entries,
                                                                    datamunge_algorithms_LexBFSTrace* out);

/** @brief Checks whether @p order is a perfect elimination order.
 *  @param n Vertex count.
 *  @param row_offsets row_count + 1 offsets.
 *  @param row_count Rows (must equal n).
 *  @param targets Entries.
 *  @param order Candidate permutation.
 *  @param order_size Its length.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("PEO complete permutation shape", "PEO complete permutation",
 *          graph errors); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_check_perfect_elimination_order(
    int n, const size_t* row_offsets, size_t row_count, const int* targets, const int* order, size_t order_size,
    datamunge_algorithms_PerfectEliminationCheck* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LexBFSTrace_free(datamunge_algorithms_LexBFSTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LEX_BFS_H */
