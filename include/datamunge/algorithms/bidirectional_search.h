/** @file bidirectional_search.h
 *  @brief Bidirectional breadth-first search and bidirectional Dijkstra, with one-directional
 *         baselines that report the same work counters, and ball-size profiles.
 *
 *  Unweighted edges are interleaved (u, v) pairs; weighted edges are
 *  datamunge_algorithms_PairSearchEdge triples. The backward searches follow edges in reverse.
 *
 *  C++: datamunge/algorithms/bidirectional_search.hpp wraps this API.
 *
 *  Reference: Pohl (1971), Bi-directional search, Machine Intelligence 6.
 */
#ifndef DATAMUNGE_ALGORITHMS_BIDIRECTIONAL_SEARCH_H
#define DATAMUNGE_ALGORITHMS_BIDIRECTIONAL_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A weighted directed edge u -> v. */
typedef struct datamunge_algorithms_PairSearchEdge {
  size_t u;      /**< Tail. */
  size_t v;      /**< Head. */
  double weight; /**< Non-negative weight. */
} datamunge_algorithms_PairSearchEdge;

/** @brief Result of a single-pair search, with work counters. Release with
 *         datamunge_algorithms_PairSearchResult_free(). */
typedef struct datamunge_algorithms_PairSearchResult {
  size_t* path;             /**< Vertices from start to goal (NULL when not found). */
  size_t path_size;         /**< Path length in vertices. */
  bool found;               /**< Whether the goal is reachable. */
  double distance;          /**< Edge count or total weight; +inf when not found. */
  size_t forward_expanded;  /**< Vertices expanded from the start. */
  size_t backward_expanded; /**< Vertices expanded from the goal (0 for one-directional). */
  size_t edges_scanned;     /**< Edge relaxations in both directions. */
  size_t meeting_vertex;    /**< Where the searches joined (the goal for one-directional). */
} datamunge_algorithms_PairSearchResult;

/** @brief Releases a result's path and zeroes it (NULL is accepted).
 *  @param r The result. */
DATAMUNGE_C_API void datamunge_algorithms_PairSearchResult_free(datamunge_algorithms_PairSearchResult* r);

/** @brief Breadth-first search from start that stops once goal is dequeued.
 *  @param n Vertices.
 *  @param edges Interleaved (u, v) pairs.
 *  @param edge_count Number of edges.
 *  @param start Start vertex.
 *  @param goal Goal vertex.
 *  @param directed Whether edges are one-way.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("pair search: start or goal out of range",
 *          "pair search: endpoint out of range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bfs_pair_search(size_t n, const size_t* edges,
                                                                      size_t edge_count, size_t start, size_t goal,
                                                                      bool directed,
                                                                      datamunge_algorithms_PairSearchResult* out);

/** @brief Bidirectional BFS: expands one full layer of the smaller frontier per round and stops
 *         after the first layer that meets the other side; the best meeting edge of that layer
 *         gives a shortest path.
 *  @param n Vertices.
 *  @param edges Interleaved (u, v) pairs.
 *  @param edge_count Number of edges.
 *  @param start Start vertex.
 *  @param goal Goal vertex.
 *  @param directed Whether edges are one-way.
 *  @param out Receives the result.
 *  @return As datamunge_algorithms_bfs_pair_search(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bidirectional_bfs(size_t n, const size_t* edges,
                                                                        size_t edge_count, size_t start, size_t goal,
                                                                        bool directed,
                                                                        datamunge_algorithms_PairSearchResult* out);

/** @brief Dijkstra from start that stops once goal is settled.
 *  @param n Vertices.
 *  @param edges Directed weighted edges.
 *  @param edge_count Number of edges.
 *  @param start Start vertex.
 *  @param goal Goal vertex.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (as above, and "pair search: weights must
 *          be non-negative"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dijkstra_pair_search(
    size_t n, const datamunge_algorithms_PairSearchEdge* edges, size_t edge_count, size_t start, size_t goal,
    datamunge_algorithms_PairSearchResult* out);

/** @brief Bidirectional Dijkstra: the side with the smaller heap top settles next; stops when
 *         the two top keys sum to at least the best joined length mu.
 *  @param n Vertices.
 *  @param edges Directed weighted edges.
 *  @param edge_count Number of edges.
 *  @param start Start vertex.
 *  @param goal Goal vertex.
 *  @param out Receives the result.
 *  @return As datamunge_algorithms_dijkstra_pair_search(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bidirectional_dijkstra(
    size_t n, const datamunge_algorithms_PairSearchEdge* edges, size_t edge_count, size_t start, size_t goal,
    datamunge_algorithms_PairSearchResult* out);

/** @brief Ball sizes: counts[r] is the number of vertices within r edges of source.
 *  @param n Vertices.
 *  @param edges Interleaved (u, v) pairs.
 *  @param edge_count Number of edges.
 *  @param source Centre vertex.
 *  @param max_radius Largest radius.
 *  @param directed Whether edges are one-way.
 *  @param counts Receives max_radius + 1 nondecreasing counts (caller buffer).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (as above); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ball_sizes(size_t n, const size_t* edges, size_t edge_count,
                                                                 size_t source, size_t max_radius, bool directed,
                                                                 size_t* counts);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BIDIRECTIONAL_SEARCH_H */
