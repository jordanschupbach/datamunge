/** @file tarjan_lca.h
 *  @brief Tarjan's offline lowest common ancestors: one iterative DFS over a validated tree with a
 *         rank/path-compression union-find, answering each query when its second endpoint
 *         finishes, with work counters and an optional event record.
 *
 *  C++: datamunge/algorithms/tarjan_lca.hpp wraps this API (datamunge::algorithms::tarjan_lca_run,
 *  tarjan_lca_trace, tarjan_offline_lca).
 *
 *  Reference: Gabow and Tarjan (1983), A Linear-Time Algorithm for a Special Case of Disjoint Set
 *  Union, STOC '83; R. E. Tarjan (1979), Applications of Path Compression on Balanced Trees, J. ACM 26(4).
 */
#ifndef DATAMUNGE_ALGORITHMS_TARJAN_LCA_H
#define DATAMUNGE_ALGORITHMS_TARJAN_LCA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A vertex pair (tree edge or query). */
typedef struct datamunge_algorithms_TarjanLCAPair {
  size_t first;  /**< First vertex. */
  size_t second; /**< Second vertex. */
} datamunge_algorithms_TarjanLCAPair;

/** @brief Geometry and history limits (zero disables a limit). */
typedef struct datamunge_algorithms_TarjanLCAOptions {
  size_t max_vertices; /**< Vertices (default 1000000). */
  size_t max_queries;  /**< Queries (default 1000000). */
  size_t max_records;  /**< Captured events (default 1000000). */
} datamunge_algorithms_TarjanLCAOptions;

/** @brief One producer event. */
typedef struct datamunge_algorithms_TarjanLCAStep {
  const char* action;    /**< Static "enter", "black", "answer" or "union". */
  size_t vertex;         /**< Event node, or the parent receiving a union. */
  size_t other;          /**< Query partner or merged child; n when unused. */
  size_t query;          /**< Query index when answering; query count when unused. */
  size_t representative; /**< Union-find representative. */
  size_t ancestor;       /**< Ancestor of that representative. */
} datamunge_algorithms_TarjanLCAStep;

/** @brief Answers, orders, counters and history. Release with datamunge_algorithms_TarjanLCARun_free(). */
typedef struct datamunge_algorithms_TarjanLCARun {
  size_t* lca;            /**< Answer per query. */
  size_t lca_count;       /**< Number of queries. */
  size_t* entered;        /**< DFS entry order (n nodes). */
  size_t* finished;       /**< Finish order (n nodes). */
  size_t node_count;      /**< n. */
  size_t preflight_nodes; /**< Validation traversal nodes. */
  size_t preflight_edges; /**< Validation adjacency entries. */
  size_t edge_visits;     /**< Producer adjacency entries. */
  size_t query_visits;    /**< Endpoint-list entries inspected. */
  size_t answer_writes;   /**< Answer assignments. */
  size_t unions;          /**< Completed merges. */
  size_t find_calls;      /**< Union-find calls. */
  size_t parent_hops;     /**< Representative-search parent hops. */
  datamunge_algorithms_TarjanLCAStep* steps; /**< Events (trace only). */
  size_t step_count;      /**< Number of events. */
} datamunge_algorithms_TarjanLCARun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_TarjanLCAOptions datamunge_algorithms_TarjanLCAOptions_default(void);

/** @brief Answers every query on the tree of @p n vertices and n - 1 @p edges rooted at @p root.
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LCA tree/root count", "LCA tree endpoints/loop",
 *          "LCA query endpoint", "LCA cycle/duplicate", "LCA disconnected tree"); DATAMUNGE_LENGTH_ERROR
 *          ("LCA geometry", "LCA counter"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tarjan_lca_run(
    size_t n, size_t root, const datamunge_algorithms_TarjanLCAPair* edges, size_t edge_count,
    const datamunge_algorithms_TarjanLCAPair* queries, size_t query_count,
    const datamunge_algorithms_TarjanLCAOptions* options, datamunge_algorithms_TarjanLCARun* out);

/** @brief As datamunge_algorithms_tarjan_lca_run(), also recording every event
 *         (additional DATAMUNGE_LENGTH_ERROR "LCA history"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tarjan_lca_trace(
    size_t n, size_t root, const datamunge_algorithms_TarjanLCAPair* edges, size_t edge_count,
    const datamunge_algorithms_TarjanLCAPair* queries, size_t query_count,
    const datamunge_algorithms_TarjanLCAOptions* options, datamunge_algorithms_TarjanLCARun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_TarjanLCARun_free(datamunge_algorithms_TarjanLCARun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TARJAN_LCA_H */
