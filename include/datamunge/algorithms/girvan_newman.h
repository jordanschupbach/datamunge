/** @file girvan_newman.h
 *  @brief Unweighted edge betweenness (Brandes), Girvan-Newman batch community cuts, modularity,
 *         primitive event records and synthetic test graphs.
 *
 *  Input edges are canonicalized (loops dropped, endpoints ordered, sorted, duplicates removed).
 *  Raw edge scores sum over every ordered source, so they are twice the conventional undirected
 *  betweenness. Each Girvan-Newman round removes every edge whose raw score is within 1e-12 of
 *  the round maximum, until at least target components exist or no edge remains.
 *
 *  C++: datamunge/algorithms/girvan_newman.hpp wraps this API.
 *
 *  References: Brandes (2001), A faster algorithm for betweenness centrality, J. Math. Sociol.
 *  25(2); Girvan and Newman (2002), Community structure in social and biological networks, PNAS 99(12).
 */
#ifndef DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_H
#define DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One edge (endpoints are zero-based vertex ids). */
typedef struct datamunge_algorithms_NetworkEdge {
  size_t first;  /**< First endpoint. */
  size_t second; /**< Second endpoint. */
} datamunge_algorithms_NetworkEdge;

/** @brief Vertex count and edge list. Release with datamunge_algorithms_NetworkGraph_free(). */
typedef struct datamunge_algorithms_NetworkGraph {
  size_t vertex_count;                     /**< Number of vertices. */
  datamunge_algorithms_NetworkEdge* edges; /**< Edges. */
  size_t edge_count;                       /**< Number of edges. */
} datamunge_algorithms_NetworkGraph;

/** @brief Work counts. */
typedef struct datamunge_algorithms_GirvanNewmanWork {
  size_t input_edges;               /**< Raw edge count. */
  size_t component_passes;          /**< Component computations. */
  size_t component_vertices;        /**< Component BFS pops. */
  size_t component_neighbor_checks; /**< Component adjacency entries examined. */
  size_t rounds;                    /**< Scored rounds. */
  size_t source_initializations;    /**< Brandes sources. */
  size_t source_slots;              /**< Vertex slots initialized per source, summed. */
  size_t bfs_pops;                  /**< Brandes BFS pops. */
  size_t neighbor_checks;           /**< Brandes adjacency entries examined. */
  size_t discoveries;               /**< Brandes discoveries. */
  size_t path_updates;              /**< Path-count additions. */
  size_t dependency_updates;        /**< Dependency contributions. */
  size_t edge_search_comparisons;   /**< Comparisons of the lower-bound edge search. */
  size_t edge_scores;               /**< Edge-score rows. */
  size_t edge_decisions;            /**< Keep/remove decisions. */
  size_t removed_edges;             /**< Removed edges. */
} datamunge_algorithms_GirvanNewmanWork;

/** @brief Edge betweenness. Release with datamunge_algorithms_EdgeBetweenness_free(). */
typedef struct datamunge_algorithms_EdgeBetweenness {
  datamunge_algorithms_NetworkEdge* edges;    /**< Canonical edges (ascending). */
  double* raw_scores;                         /**< Source-summed scores. */
  double* scores;                             /**< raw_scores / 2. */
  size_t edge_count;                          /**< Number of edges. */
  datamunge_algorithms_GirvanNewmanWork work; /**< Counts. */
  double max_paths;                           /**< Largest shortest-path count. */
  bool path_counts_integer_guaranteed;        /**< Every path addition stayed within 2^53. */
} datamunge_algorithms_EdgeBetweenness;

/** @brief Communities. Release with datamunge_algorithms_GirvanNewmanRun_free(). */
typedef struct datamunge_algorithms_GirvanNewmanRun {
  size_t* members;                            /**< Group members, group after group, in BFS order. */
  size_t* offsets;                            /**< group_count + 1 offsets into members. */
  size_t group_count;                         /**< Number of groups. */
  datamunge_algorithms_GirvanNewmanWork work; /**< Counts. */
  double max_paths;                           /**< Largest path count over scored rounds (0 if none). */
  bool path_counts_integer_guaranteed;        /**< As in EdgeBetweenness. */
} datamunge_algorithms_GirvanNewmanRun;

/** @brief Record kinds. */
typedef enum datamunge_algorithms_GirvanNewmanEventKind {
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_CANONICAL = 0,   /**< Canonical edge count. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_EDGE = 1,        /**< One canonical edge. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_ROUND = 2,       /**< Start of a round. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_COMPONENTS = 3,  /**< Number of components. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_COMPONENT = 4,   /**< Start of a component. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_VERTEX = 5,      /**< Component member. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_SOURCE = 6,      /**< Brandes source. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_POP = 7,         /**< Brandes pop. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_SCAN = 8,        /**< Neighbour examined. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_DISCOVER = 9,    /**< First discovery. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_PATH = 10,       /**< Path-count addition. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_DEPENDENCY = 11, /**< Dependency contribution. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_EDGE_SCORE = 12, /**< Final raw edge score. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_MAXIMUM = 13,    /**< Round maximum. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_KEEP = 14,       /**< Keep/remove decision. */
  DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_STOP = 15        /**< Terminal components. */
} datamunge_algorithms_GirvanNewmanEventKind;

/** @brief One record (field meanings depend on kind; see the C++ GirvanNewmanEvent). */
typedef struct datamunge_algorithms_GirvanNewmanEvent {
  datamunge_algorithms_GirvanNewmanEventKind kind; /**< Kind. */
  size_t round;                                    /**< Round. */
  size_t source;                                   /**< Brandes source. */
  size_t u;                                        /**< Predecessor, popped vertex or member. */
  size_t v;                                        /**< Neighbour or successor. */
  size_t index;                                    /**< Edge or component index. */
  size_t count;                                    /**< Edge, component or group count. */
  int distance;                                    /**< BFS distance (-1 before discovery). */
  double paths_u;                                  /**< Path count of u. */
  double paths_v;                                  /**< Path count of v. */
  double dependency_v;                             /**< Successor dependency. */
  double contribution;                             /**< Contribution. */
  double dependency_u;                             /**< Predecessor dependency after accumulation. */
  double score;                                    /**< Edge score. */
  double maximum;                                  /**< Round maximum. */
  bool accepted;                                   /**< Keep decision. */
} datamunge_algorithms_GirvanNewmanEvent;

/** @brief Run and records. Release with datamunge_algorithms_GirvanNewmanTrace_free(). */
typedef struct datamunge_algorithms_GirvanNewmanTrace {
  datamunge_algorithms_GirvanNewmanRun run;       /**< The run. */
  datamunge_algorithms_GirvanNewmanEvent* events; /**< Records. */
  size_t event_count;                             /**< Number of records. */
} datamunge_algorithms_GirvanNewmanTrace;

/** @brief Betweenness and records. Release with datamunge_algorithms_EdgeBetweennessTrace_free(). */
typedef struct datamunge_algorithms_EdgeBetweennessTrace {
  datamunge_algorithms_EdgeBetweenness result;    /**< The result. */
  datamunge_algorithms_GirvanNewmanEvent* events; /**< Records. */
  size_t event_count;                             /**< Number of records. */
} datamunge_algorithms_EdgeBetweennessTrace;

/** @brief Releases @p g and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_NetworkGraph_free(datamunge_algorithms_NetworkGraph* g);
/** @brief Releases @p b and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_EdgeBetweenness_free(datamunge_algorithms_EdgeBetweenness* b);
/** @brief Releases @p r and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GirvanNewmanRun_free(datamunge_algorithms_GirvanNewmanRun* r);
/** @brief Releases @p t and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GirvanNewmanTrace_free(datamunge_algorithms_GirvanNewmanTrace* t);
/** @brief Releases @p t and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_EdgeBetweennessTrace_free(datamunge_algorithms_EdgeBetweennessTrace* t);

/** @brief Edge betweenness of the canonical graph.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an endpoint >= n; DATAMUNGE_LENGTH_ERROR if n exceeds INT_MAX or a
 *          counter overflows; DATAMUNGE_OVERFLOW for a nonfinite path/dependency/score; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_edge_betweenness(size_t vertex_count,
                                                                       const datamunge_algorithms_NetworkEdge* edges,
                                                                       size_t edge_count,
                                                                       datamunge_algorithms_EdgeBetweenness* out);
/** @brief Edge betweenness with records (max_records 0 disables the quota).
 *  @return As datamunge_algorithms_edge_betweenness(); DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_edge_betweenness_trace(
    size_t vertex_count, const datamunge_algorithms_NetworkEdge* edges, size_t edge_count, size_t max_records,
    datamunge_algorithms_EdgeBetweennessTrace* out);
/** @brief Girvan-Newman communities.
 *  @return As datamunge_algorithms_edge_betweenness(); DATAMUNGE_INVALID_ARGUMENT unless 1 <= target <= max(1, n). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_girvan_newman_run(size_t vertex_count,
                                                                        const datamunge_algorithms_NetworkEdge* edges,
                                                                        size_t edge_count, size_t target_communities,
                                                                        datamunge_algorithms_GirvanNewmanRun* out);
/** @brief Girvan-Newman with records (max_records 0 disables the quota).
 *  @return As datamunge_algorithms_girvan_newman_run(); DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_girvan_newman_trace(
    size_t vertex_count, const datamunge_algorithms_NetworkEdge* edges, size_t edge_count, size_t target_communities,
    size_t max_records, datamunge_algorithms_GirvanNewmanTrace* out);
/** @brief Newman modularity of a partition given as group rows (pointers and sizes).
 *  @return DATAMUNGE_INVALID_ARGUMENT for a bad endpoint or an empty, invalid, duplicated or incomplete partition;
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_graph_modularity(
    size_t vertex_count, const datamunge_algorithms_NetworkEdge* edges, size_t edge_count,
    const size_t* const* groups, const size_t* group_sizes, size_t group_count, double* out);
/** @brief Two cliques of sizes left and right joined by bridges edges (max_vertices 0 disables the quota).
 *  @return DATAMUNGE_INVALID_ARGUMENT for zero sizes or bridges > min(left, right); DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_clique_bridge_graph(size_t left_count, size_t right_count,
                                                                          size_t bridges, size_t max_vertices,
                                                                          datamunge_algorithms_NetworkGraph* out);
/** @brief Complete bipartite links between consecutive layers of width vertices (max_vertices 0 disables the quota).
 *  @return DATAMUNGE_INVALID_ARGUMENT for zero dimensions; DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_layered_graph(size_t layers, size_t width, size_t max_vertices,
                                                                    datamunge_algorithms_NetworkGraph* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_H */
