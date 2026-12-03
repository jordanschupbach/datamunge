/** @file search_batch.h
 *  @brief Small unweighted graph searches: backtracking (depth-first with path undo), greedy
 *         best-first, beam search, beam-stack search and bidirectional BFS.
 *
 *  Edges are interleaved (u, v) pairs. Results are datamunge_algorithms_UnweightedSearchResult
 *  (release with datamunge_algorithms_UnweightedSearchResult_free()).
 *
 *  C++: datamunge/algorithms/search_batch.hpp wraps this API.
 *
 *  Reference: Russell and Norvig (2021), Artificial Intelligence: A Modern Approach, 4th ed., ch. 3-4;
 *  Zhou and Hansen (2005), Beam-stack search, ICAPS.
 */
#ifndef DATAMUNGE_ALGORITHMS_SEARCH_BATCH_H
#define DATAMUNGE_ALGORITHMS_SEARCH_BATCH_H

#include <datamunge/algorithms/unweighted_search_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Depth-first search that keeps only the current path; order lists every visit.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an out-of-range terminal or edge endpoint, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_backtracking_search(
    size_t n, const size_t* edges, size_t edge_count, size_t start, size_t goal, bool directed,
    datamunge_algorithms_UnweightedSearchResult* out);

/** @brief Greedy best-first search by @p heuristic (n values; ties by vertex id).
 *  @return As datamunge_algorithms_backtracking_search(), plus DATAMUNGE_INVALID_ARGUMENT for a heuristic of
 *          the wrong size. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_best_first_search(
    size_t n, const size_t* edges, size_t edge_count, size_t start, size_t goal, const double* heuristic,
    size_t heuristic_size, bool directed, datamunge_algorithms_UnweightedSearchResult* out);

/** @brief Beam search keeping the @p width best simple paths per layer (stable ascending heuristic order).
 *  @return As datamunge_algorithms_best_first_search(), plus DATAMUNGE_INVALID_ARGUMENT for width 0. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_beam_search(
    size_t n, const size_t* edges, size_t edge_count, size_t start, size_t goal, const double* heuristic,
    size_t heuristic_size, size_t width, bool directed, datamunge_algorithms_UnweightedSearchResult* out);

/** @brief Beam-stack search: pruned paths are deferred on a stack and resumed when the beam empties.
 *  @return As datamunge_algorithms_beam_search(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_beam_stack_search(
    size_t n, const size_t* edges, size_t edge_count, size_t start, size_t goal, const double* heuristic,
    size_t heuristic_size, size_t width, bool directed, datamunge_algorithms_UnweightedSearchResult* out);

/** @brief Undirected bidirectional BFS; order equals the path.
 *  @return As datamunge_algorithms_backtracking_search(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bidirectional_search(
    size_t n, const size_t* edges, size_t edge_count, size_t start, size_t goal,
    datamunge_algorithms_UnweightedSearchResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SEARCH_BATCH_H */
