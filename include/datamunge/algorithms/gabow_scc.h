/** @file gabow_scc.h
 *  @brief Validated iterative path-based (Gabow) strong components with traversal counts,
 *         state snapshots, partition comparison and quotient summaries.
 *
 *  Graphs are borrowed adjacency rows of int vertex IDs with their widths; loops, duplicates
 *  and neighbor order are kept. Component IDs are raw closure order (reverse topological).
 *
 *  C++: datamunge/algorithms/gabow_scc.hpp wraps this API.
 *
 *  Reference: Gabow (2000), Path-based depth-first search for strong and biconnected
 *  components, Inf. Process. Lett. 74.
 */
#ifndef DATAMUNGE_ALGORITHMS_GABOW_SCC_H
#define DATAMUNGE_ALGORITHMS_GABOW_SCC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Vertices of datamunge_algorithms_gabow_scc_example_graph(). */
#define DATAMUNGE_ALGORITHMS_GABOW_EXAMPLE_VERTICES 8
/** @brief Edges of datamunge_algorithms_gabow_scc_example_graph(). */
#define DATAMUNGE_ALGORITHMS_GABOW_EXAMPLE_EDGES 10

/** @brief Borrowed adjacency rows. */
typedef struct datamunge_algorithms_SccAdjacency {
  const int* const* rows; /**< Neighbor rows. */
  const size_t* widths;   /**< Length of each row. */
  size_t count;           /**< Number of rows. */
} datamunge_algorithms_SccAdjacency;

/** @brief Traversal operations and peak stack lengths. */
typedef struct datamunge_algorithms_GabowWork {
  size_t visited_vertices;   /**< First visits. */
  size_t edges_examined;     /**< Adjacency entries consumed. */
  size_t tree_edges;         /**< Edges to undiscovered vertices. */
  size_t open_edges;         /**< Edges to discovered, unassigned vertices. */
  size_t closed_edges;       /**< Edges to assigned vertices. */
  size_t root_pushes;        /**< Candidate-root pushes. */
  size_t root_pops;          /**< Candidate-root pops. */
  size_t root_collapses;     /**< Root pops caused by an open edge. */
  size_t component_closures; /**< Completed components. */
  size_t assignments;        /**< Vertex assignments. */
  size_t dfs_pushes;         /**< DFS frame pushes. */
  size_t dfs_pops;           /**< DFS frame pops. */
  size_t open_pushes;        /**< Open-stack pushes. */
  size_t open_pops;          /**< Open-stack pops. */
  size_t peak_dfs;           /**< Largest DFS stack. */
  size_t peak_open;          /**< Largest open stack. */
  size_t peak_roots;         /**< Largest boundary stack. */
  size_t event_count;        /**< State transitions observed. */
} datamunge_algorithms_GabowWork;

/** @brief One suspended DFS frame. */
typedef struct datamunge_algorithms_GabowDfsFrame {
  int vertex;  /**< Vertex. */
  size_t next; /**< Next neighbor index. */
} datamunge_algorithms_GabowDfsFrame;

/** @brief Transition kinds. */
typedef enum datamunge_algorithms_GabowEventKind {
  DATAMUNGE_ALGORITHMS_GABOW_ENTER = 0,      /**< "enter": first visit. */
  DATAMUNGE_ALGORITHMS_GABOW_EDGE = 1,       /**< "edge": one adjacency entry consumed. */
  DATAMUNGE_ALGORITHMS_GABOW_COLLAPSE = 2,   /**< "collapse": boundary pop on an open edge. */
  DATAMUNGE_ALGORITHMS_GABOW_CLOSE_ROOT = 3, /**< "close-root": component root popped. */
  DATAMUNGE_ALGORITHMS_GABOW_ASSIGN = 4,     /**< "assign": one vertex labeled. */
  DATAMUNGE_ALGORITHMS_GABOW_FINISH = 5      /**< "finish": DFS frame popped. */
} datamunge_algorithms_GabowEventKind;

/** @brief State after one transition. The arrays share one allocation that starts at stack. */
typedef struct datamunge_algorithms_GabowEvent {
  datamunge_algorithms_GabowEventKind kind; /**< Transition. */
  int u;                                    /**< Current (or finished) vertex. */
  int v;                                    /**< Edge/collapse target or assigned vertex; otherwise -1. */
  int counter;                              /**< Preorder counter. */
  int ncomp;                                /**< Closed components. */
  datamunge_algorithms_GabowDfsFrame* stack; /**< Active DFS frames, bottom to top. */
  size_t stack_count;                       /**< Number of frames. */
  int* comp;                                /**< n labels (-1 unassigned). */
  int* preorder;                            /**< n discovery numbers (0 undiscovered). */
  int* path;                                /**< Open stack S, bottom to top. */
  size_t path_count;                        /**< Length of S. */
  int* roots;                               /**< Boundary stack B, bottom to top. */
  size_t root_count;                        /**< Length of B. */
} datamunge_algorithms_GabowEvent;

/** @brief Components and work. Release with datamunge_algorithms_GabowResult_free(). */
typedef struct datamunge_algorithms_GabowResult {
  int* components;                    /**< One label per vertex. */
  size_t n;                           /**< Vertices. */
  datamunge_algorithms_GabowWork work; /**< Counts. */
} datamunge_algorithms_GabowResult;

/** @brief Graph copy and snapshots. Release with datamunge_algorithms_GabowTrace_free(). */
typedef struct datamunge_algorithms_GabowTrace {
  datamunge_algorithms_GabowResult result; /**< Components and work. */
  int* adjacency;                          /**< Concatenated rows. */
  size_t* adjacency_offsets;               /**< n + 1 row offsets. */
  datamunge_algorithms_GabowEvent* events; /**< Snapshots in order. */
  size_t event_count;                      /**< Number of snapshots. */
  size_t captured_entries;                 /**< Input entries plus snapshot records/elements. */
} datamunge_algorithms_GabowTrace;

/** @brief Label groups and the deduplicated quotient graph. Release with datamunge_algorithms_SccSummary_free(). */
typedef struct datamunge_algorithms_SccSummary {
  size_t group_count;        /**< Distinct labels. */
  int* labels;               /**< Labels in ascending order. */
  size_t* group_offsets;     /**< group_count + 1 offsets into group_vertices. */
  int* group_vertices;       /**< Members of each group in ascending order. */
  size_t* adjacency_offsets; /**< group_count + 1 offsets into adjacency. */
  int* adjacency;            /**< Sorted unique quotient arcs by dense group index. */
  size_t internal_edges;     /**< Entries within a group. */
  size_t cross_edges;        /**< Entries across groups. */
  size_t unique_cross_edges; /**< Quotient arcs. */
  bool reverse_topological;  /**< Every cross entry strictly decreases its label. */
} datamunge_algorithms_SccSummary;

/** @brief The name of @p kind ("enter", "edge", "collapse", "close-root", "assign", "finish"). */
DATAMUNGE_C_API const char* datamunge_algorithms_gabow_event_kind_name(datamunge_algorithms_GabowEventKind kind);

/** @brief Releases @p r and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GabowResult_free(datamunge_algorithms_GabowResult* r);
/** @brief Releases @p t and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GabowTrace_free(datamunge_algorithms_GabowTrace* t);
/** @brief Releases @p s and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_SccSummary_free(datamunge_algorithms_SccSummary* s);

/** @brief Strong components with work counts.
 *  @return DATAMUNGE_INVALID_ARGUMENT for negative n, a row count other than n or an endpoint outside
 *          0..n-1; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gabow_scc_work(int n, datamunge_algorithms_SccAdjacency adj,
                                                                     datamunge_algorithms_GabowResult* out);

/** @brief Entry bound of a full trace: N + E + (E + 4N)(1 + 5N).
 *  @return DATAMUNGE_INVALID_ARGUMENT for negative n or n = 0 with edges; DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gabow_scc_trace_entries(int n, size_t edges, size_t* out);

/** @brief Runs and records every transition (max_entries 0 disables the quota).
 *  @return As datamunge_algorithms_gabow_scc_work(), or DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gabow_scc_trace(int n, datamunge_algorithms_SccAdjacency adj,
                                                                      size_t max_entries,
                                                                      datamunge_algorithms_GabowTrace* out);

/** @brief Whether two labelings describe the same partition.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a negative label; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_scc_same_partition(const int* a, size_t a_count, const int* b,
                                                                         size_t b_count, bool* out);

/** @brief Groups the labels and builds the quotient graph.
 *  @return DATAMUNGE_LENGTH_ERROR if there are more than INT_MAX vertices; DATAMUNGE_INVALID_ARGUMENT
 *          for an endpoint, a negative label or a label count mismatch; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_scc_summary(datamunge_algorithms_SccAdjacency adj,
                                                                  const int* components, size_t count,
                                                                  datamunge_algorithms_SccSummary* out);

/** @brief Writes the eight-vertex cycle-chain fixture: row lengths into @p widths (8) and the
 *         concatenated neighbors into @p neighbors (10). */
DATAMUNGE_C_API void datamunge_algorithms_gabow_scc_example_graph(size_t* widths, int* neighbors);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GABOW_SCC_H */
