/** @file blossom.h
 *  @brief Maximum-cardinality general-graph matching (Edmonds' blossom algorithm), with optional
 *         records of contractions and lifted augmenting paths.
 *
 *  C++: datamunge/algorithms/blossom.hpp wraps this API (datamunge::algorithms::blossom_maximum_matching
 *  and blossom_maximum_matching_trace).
 *
 *  Edges are passed flat: @p edges holds 2 * edge_count vertex indices (u0, v0, u1, v1, ...).
 *  Self-loops are ignored after validation; duplicates and input order are kept.
 *
 *  Reference: J. Edmonds (1965), Paths, trees, and flowers, doi:10.4153/CJM-1965-045-4.
 */
#ifndef DATAMUNGE_ALGORITHMS_BLOSSOM_H
#define DATAMUNGE_ALGORITHMS_BLOSSOM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Mate value of an unmatched vertex (SIZE_MAX). */
#define DATAMUNGE_ALGORITHMS_GENERAL_MATCHING_UNMATCHED ((size_t)-1)

/** @brief A matching: symmetric mates (DATAMUNGE_ALGORITHMS_GENERAL_MATCHING_UNMATCHED when
 *         unmatched) and the pair count. Release with datamunge_algorithms_GeneralMatchingResult_free(). */
typedef struct datamunge_algorithms_GeneralMatchingResult {
  size_t* mate;         /**< One partner per vertex (library-allocated). */
  size_t vertex_count;  /**< Number of entries in mate. */
  size_t size;          /**< Number of matched pairs. */
} datamunge_algorithms_GeneralMatchingResult;

/** @brief One odd-cycle contraction, with its members as sorted original vertices. */
typedef struct datamunge_algorithms_BlossomContraction {
  size_t search_index;  /**< Zero-based root search. */
  size_t root;          /**< Free root of that search. */
  size_t base;          /**< Representative vertex of the merged blossom. */
  size_t first;         /**< First endpoint of the edge closing the odd cycle. */
  size_t second;        /**< Second endpoint of that edge. */
  size_t* members;      /**< Every original vertex of the blossom, ascending. */
  size_t member_count;  /**< Number of members. */
} datamunge_algorithms_BlossomContraction;

/** @brief One lifted augmenting path and the matching right after flipping it. */
typedef struct datamunge_algorithms_MatchingAugmentation {
  size_t search_index;  /**< Root search that found the path. */
  size_t* path;         /**< Path in root-to-free-endpoint order. */
  size_t path_count;    /**< Number of path vertices. */
  datamunge_algorithms_GeneralMatchingResult matching; /**< Matching after the flip. */
} datamunge_algorithms_MatchingAugmentation;

/** @brief Final matching, contractions, augmentations and work counters.
 *  Release with datamunge_algorithms_GeneralMatchingTrace_free(). */
typedef struct datamunge_algorithms_GeneralMatchingTrace {
  datamunge_algorithms_GeneralMatchingResult result;      /**< The maximum matching. */
  datamunge_algorithms_BlossomContraction* contractions;  /**< Contractions in order. */
  size_t contraction_count;                               /**< Number of contractions. */
  datamunge_algorithms_MatchingAugmentation* augmentations; /**< Augmentations in order. */
  size_t augmentation_count;                              /**< Number of augmentations. */
  size_t searches;                                        /**< Root searches run. */
  size_t edge_scans;                                      /**< Adjacency entries inspected. */
} datamunge_algorithms_GeneralMatchingTrace;

/** @brief Maximum-cardinality matching of an undirected general graph.
 *  @param vertex_count Number of vertices, at most INT_MAX.
 *  @param edges 2 * edge_count endpoints (may be NULL when edge_count is 0).
 *  @param edge_count Number of edges.
 *  @param out Receives the matching (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR if vertex_count exceeds INT_MAX;
 *          DATAMUNGE_INVALID_ARGUMENT if an endpoint is out of range; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_blossom_maximum_matching(
    size_t vertex_count, const size_t* edges, size_t edge_count, datamunge_algorithms_GeneralMatchingResult* out);

/** @brief The same search, recording contractions, lifted paths and counters.
 *  @param vertex_count Number of vertices, at most INT_MAX.
 *  @param edges 2 * edge_count endpoints.
 *  @param edge_count Number of edges.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_blossom_maximum_matching(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_blossom_maximum_matching_trace(
    size_t vertex_count, const size_t* edges, size_t edge_count, datamunge_algorithms_GeneralMatchingTrace* out);

/** @brief Releases the members of a matching and zeroes it (NULL is ignored).
 *  @param result The matching. */
DATAMUNGE_C_API void datamunge_algorithms_GeneralMatchingResult_free(datamunge_algorithms_GeneralMatchingResult* result);

/** @brief Releases the members of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_GeneralMatchingTrace_free(datamunge_algorithms_GeneralMatchingTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BLOSSOM_H */
