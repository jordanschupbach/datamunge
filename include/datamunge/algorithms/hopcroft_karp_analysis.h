/** @file hopcroft_karp_analysis.h
 *  @brief Fixed and generated bipartite graphs for Hopcroft-Karp studies, and a two-column
 *         matching plot written into a plot builder.
 *
 *  Edges are interleaved (left, right) pairs, as in hopcroft_karp.h.
 *  C++: datamunge/algorithms/hopcroft_karp_analysis.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_HOPCROFT_KARP_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_HOPCROFT_KARP_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief The 5 x 4 example graph (8 edges; maximum matching 4).
 *  @param n_left Receives 5.  @param n_right Receives 4.  @param edge_count Receives 8.
 *  @return The static interleaved edge list. */
DATAMUNGE_C_API const size_t* datamunge_algorithms_hopcroft_karp_example_graph(size_t* n_left, size_t* n_right,
                                                                               size_t* edge_count);

/** @brief The 6 x 6 graph with 15 edges used to show the phase cutoff.
 *  @param n_left Receives 6.  @param n_right Receives 6.  @param edge_count Receives 15.
 *  @return The static interleaved edge list. */
DATAMUNGE_C_API const size_t* datamunge_algorithms_hopcroft_karp_cutoff_graph(size_t* n_left, size_t* n_right,
                                                                              size_t* edge_count);

/** @brief The chain graph on @p side_size vertices per side: (u, u), (u, u + 1) for u below
 *         side_size - 1, then (side_size - 1, 0); 2 side_size - 1 edges (none for size 0).
 *  @param side_size Vertices per side.
 *  @param max_vertices Cap on 2 side_size; 0 disables it.
 *  @param edges Receives the interleaved edges (NULL when empty), released with datamunge_free().
 *  @param edge_count Receives their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("matching chain vertex overflow", "matching
 *          chain vertex cap", "matching chain edge count"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopcroft_karp_chain_graph(size_t side_size, size_t max_vertices,
                                                                                size_t** edges, size_t* edge_count);

/** @brief Validates a matching against its graph and draws it: eligible edges as grey lines,
 *         matched pairs as blue lines from x = 0 (left) to x = 1 (right), then the vertices.
 *  @param p Builder (normally an empty plot).
 *  @param n_left,n_right Side sizes.  @param edges Interleaved edges.  @param edge_count Their number.
 *  @param match_left Right partner per left vertex or DATAMUNGE_ALGORITHMS_BIPARTITE_UNMATCHED.
 *  @param n_match_left Its length.
 *  @param match_right Left partner per right vertex or the sentinel.  @param n_match_right Its length.
 *  @param matching_size Claimed matched-pair count.
 *  @param title Plot title.
 *  @param max_vertices,max_edges Display caps; 0 disables each.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("matching plot endpoints", "matching plot
 *          dimensions", "matching plot left consistency", "matching plot right consistency",
 *          "matching plot cardinality"); DATAMUNGE_LENGTH_ERROR ("matching plot vertex
 *          overflow", "matching plot display cap"); or a plot verb error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopcroft_karp_graph_plot(
    datamunge_plot_PlotBuilder* p, size_t n_left, size_t n_right, const size_t* edges, size_t edge_count,
    const size_t* match_left, size_t n_match_left, const size_t* match_right, size_t n_match_right,
    size_t matching_size, datamunge_text title, size_t max_vertices, size_t max_edges);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HOPCROFT_KARP_ANALYSIS_H */
