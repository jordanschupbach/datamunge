/** @file page_rank.h
 *  @brief PageRank by power iteration with uniform teleport and uniformly redistributed dangling
 *         mass, over a directed multigraph, with per-iteration and per-edge-transfer histories.
 *
 *  Edges are (source, destination) pairs; repeated and self edges count with multiplicity.
 *
 *  C++: datamunge/algorithms/page_rank.hpp wraps this API (page_rank, page_rank_run,
 *  page_rank_trace, page_rank_demo_edges).
 *
 *  Reference: Page, Brin, Motwani and Winograd (1999), The PageRank citation ranking.
 */
#ifndef DATAMUNGE_ALGORITHMS_PAGE_RANK_H
#define DATAMUNGE_ALGORITHMS_PAGE_RANK_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One directed edge. */
typedef struct datamunge_algorithms_PageRankEdge {
  size_t source;      /**< Source vertex. */
  size_t destination; /**< Destination vertex. */
} datamunge_algorithms_PageRankEdge;

/** @brief Controls. */
typedef struct datamunge_algorithms_PageRankOptions {
  double damping;           /**< Link-following probability in [0, 1). */
  double tolerance;         /**< Positive strict L1 stop threshold. */
  size_t max_iterations;    /**< Update budget. */
  size_t max_trace_entries; /**< History cap (traces only); zero disables it. */
} datamunge_algorithms_PageRankOptions;

/** @brief The defaults {0.85, 1e-12, 1000, 1000000}.  @return The options. */
DATAMUNGE_C_API datamunge_algorithms_PageRankOptions datamunge_algorithms_page_rank_default_options(void);

/** @brief Work and status (scores go to a caller buffer). */
typedef struct datamunge_algorithms_PageRankRun {
  size_t iterations;        /**< Committed updates. */
  size_t edge_transfers;    /**< Edge additions. */
  size_t dangling_checks;   /**< Out-degree checks. */
  double last_change;       /**< Last L1 change. */
  double contraction_bound; /**< d/(1-d) * last_change. */
  bool converged;           /**< last_change < tolerance, or empty graph. */
} datamunge_algorithms_PageRankRun;

/** @brief One edge transfer. */
typedef struct datamunge_algorithms_PageRankTransfer {
  size_t iteration;          /**< One-based update. */
  size_t source;             /**< Source. */
  size_t destination;        /**< Destination. */
  size_t out_degree;         /**< Source out-degree. */
  double source_rank;        /**< Source rank before. */
  double contribution;       /**< d * source_rank / out_degree. */
  double destination_before; /**< Destination accumulator before. */
  double destination_after;  /**< Destination accumulator after. */
} datamunge_algorithms_PageRankTransfer;

/** @brief One update (vectors at index * n in the trace arrays). */
typedef struct datamunge_algorithms_PageRankIteration {
  size_t ordinal;        /**< One-based update. */
  double dangling_mass;  /**< Rank mass without out-edges. */
  double uniform_base;   /**< (1-d)/n + d * dangling / n. */
  double l1_change;      /**< L1 change. */
  size_t transfer_begin; /**< First transfer. */
  size_t transfer_end;   /**< One past the last transfer. */
} datamunge_algorithms_PageRankIteration;

/** @brief Histories. Release with datamunge_algorithms_PageRankTrace_free(). */
typedef struct datamunge_algorithms_PageRankTrace {
  datamunge_algorithms_PageRankIteration* iterations; /**< Updates. */
  double* before;                                     /**< n ranks before each update. */
  double* after;                                      /**< n ranks after each update. */
  size_t iteration_count;                             /**< Number of updates. */
  datamunge_algorithms_PageRankTransfer* transfers;   /**< Edge transfers. */
  size_t transfer_count;                              /**< Number of transfers. */
  size_t captured_entries;                            /**< 4 + 2E + 2n + updates (1 + 2n) + transfers. */
} datamunge_algorithms_PageRankTrace;

/** @brief Runs the power iteration.
 *  @param n Vertex count.  @param edges Edges.  @param edge_count Their count.  @param options Controls.
 *  @param scores Buffer of n final ranks; NULL with n > 0 only validates the inputs (leaving @p out unset).
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("PageRank: endpoint out of range", "PageRank: complete finite
 *          numerical controls required"); DATAMUNGE_LENGTH_ERROR ("PageRank: complete graph geometry",
 *          "PageRank: count geometry"); DATAMUNGE_OVERFLOW ("PageRank: nonfinite transfer", "PageRank: nonfinite
 *          iteration"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_page_rank_run(size_t n,
                                                                    const datamunge_algorithms_PageRankEdge* edges,
                                                                    size_t edge_count,
                                                                    datamunge_algorithms_PageRankOptions options,
                                                                    double* scores,
                                                                    datamunge_algorithms_PageRankRun* out);

/** @brief Runs the power iteration with histories.
 *  @param n Vertex count.  @param edges Edges.  @param edge_count Count.  @param options Controls.
 *  @param scores Buffer of n final ranks (NULL with n > 0 validates and charges the base only).
 *  @param out Receives the run.  @param trace Receives the histories (zeroed on failure).
 *  @return As run(), plus DATAMUNGE_LENGTH_ERROR ("PageRank: actual capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_page_rank_trace(
    size_t n, const datamunge_algorithms_PageRankEdge* edges, size_t edge_count,
    datamunge_algorithms_PageRankOptions options, double* scores, datamunge_algorithms_PageRankRun* out,
    datamunge_algorithms_PageRankTrace* trace);

/** @brief Releases a trace and zeroes it (NULL is ignored).  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PageRankTrace_free(datamunge_algorithms_PageRankTrace* trace);

/** @brief The demonstration edges (0,2), (1,2), (2,2).  @param edges Buffer of 3 edges. */
DATAMUNGE_C_API void datamunge_algorithms_page_rank_demo_edges(datamunge_algorithms_PageRankEdge edges[3]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PAGE_RANK_H */
