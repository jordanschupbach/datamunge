/** @file sss_star.h
 *  @brief SSS* as null-window alpha-beta with memory (MT-SSS*) over an explicit game tree, with
 *         validated input, probe windows and transposition-bound records.
 *
 *  Trees use the flat layout of game_search.h (node 0 is the root). Node identities in the
 *  records are preorder indices.
 *
 *  C++: datamunge/algorithms/sss_star.hpp wraps this API (datamunge::algorithms::sss_star_run,
 *  sss_star_trace, sss_star, sss_example_tree).
 *
 *  References: G. C. Stockman (1979), A minimax algorithm better than alpha-beta?, Artificial
 *  Intelligence 12(2), 179-196; A. Plaat, J. Schaeffer, W. Pijls and A. de Bruin (1996), Best-first
 *  fixed-depth minimax algorithms, Artificial Intelligence 87(1-2), 255-293.
 */
#ifndef DATAMUNGE_ALGORITHMS_SSS_STAR_H
#define DATAMUNGE_ALGORITHMS_SSS_STAR_H

#include <datamunge/algorithms/game_search.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Input, work and capture policies (zero disables a policy, except max_probes). */
typedef struct datamunge_algorithms_SSSOptions {
  size_t max_nodes;         /**< Reachable input nodes (default 1000000). */
  size_t max_depth;         /**< Input depth (default 256; an intrinsic 1024 always applies). */
  size_t max_probes;        /**< Root probes (default 100000; zero returns the unresolved initial bound). */
  size_t max_search_visits; /**< Recursive search entries including table hits (default 20000000). */
  size_t max_records;       /**< Captured bound updates plus root probes (default 1000000). */
} datamunge_algorithms_SSSOptions;

/** @brief The default policies.
 *  @return {1000000, 256, 100000, 20000000, 1000000}. */
DATAMUNGE_C_INLINE datamunge_algorithms_SSSOptions datamunge_algorithms_SSSOptions_default(void) {
  datamunge_algorithms_SSSOptions o = {1000000, 256, 100000, 20000000, 1000000};
  return o;
}

/** @brief One root probe. */
typedef struct datamunge_algorithms_SSSProbe {
  size_t index;                /**< Zero-based probe. */
  double alpha;                /**< Lower window endpoint. */
  double beta;                 /**< Upper window endpoint. */
  double value;                /**< Fail-soft returned bound/value. */
  double lower;                /**< Driver lower bound after the probe. */
  double upper;                /**< Driver upper bound after the probe. */
  long long search_leaf_reads; /**< Cumulative search leaf reads. */
  long long search_visits;     /**< Cumulative recursive entries. */
  size_t table_entries;        /**< Transposition entries after the probe. */
} datamunge_algorithms_SSSProbe;

/** @brief One transposition write. */
typedef struct datamunge_algorithms_SSSBoundUpdate {
  size_t node;  /**< Preorder node identity. */
  double lower; /**< Merged lower bound. */
  double upper; /**< Merged upper bound. */
} datamunge_algorithms_SSSBoundUpdate;

/** @brief Result of a run. Release the members with datamunge_algorithms_SSSRun_free(). */
typedef struct datamunge_algorithms_SSSRun {
  datamunge_algorithms_GameResult result; /**< Current value and search counters (best_child is -1). */
  bool converged;                         /**< The driver interval closed. */
  double lower;                           /**< Final lower bound. */
  double upper;                           /**< Final upper bound. */
  size_t preflight_nodes;                 /**< Nodes visited by validation. */
  size_t preflight_leaf_reads;            /**< Leaves read by validation. */
  size_t table_hits;                      /**< Recursive entries that found prior bounds. */
  size_t probes;                          /**< Completed root probes. */
  datamunge_algorithms_SSSProbe* history; /**< Root probes (trace only). */
  size_t history_count;                   /**< Number of probes recorded. */
  datamunge_algorithms_SSSBoundUpdate* bounds; /**< Transposition writes (trace only). */
  size_t bound_count;                          /**< Number of writes recorded. */
} datamunge_algorithms_SSSRun;

/** @brief Releases a run's members and zeroes it (NULL is ignored).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SSSRun_free(datamunge_algorithms_SSSRun* run);

/** @brief Runs SSS* probes on @p tree.
 *  @param tree The game tree.
 *  @param maximizing Whether the root player maximizes.
 *  @param resolution Finite positive minimum gap between distinct leaf values.
 *  @param options Policies.
 *  @param capture Whether to record probes and bound writes.
 *  @param[out] out The run; untouched on error.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SSS: resolution", "SSS: finite terminal leaf",
 *          "SSS: empty internal node", "SSS: leaf gaps below resolution"; C only: "SSS: empty tree",
 *          "SSS: node reached twice", "SSS: child index out of range"); DATAMUNGE_LENGTH_ERROR
 *          ("SSS: depth", "SSS: nodes", "SSS: visits", "SSS: leaf counter", "SSS: records");
 *          DATAMUNGE_LOGIC_ERROR ("SSS: crossed memory interval"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sss_star_run(const datamunge_algorithms_GameTree* tree,
                                                                   bool maximizing, double resolution,
                                                                   const datamunge_algorithms_SSSOptions* options,
                                                                   bool capture, datamunge_algorithms_SSSRun* out);

/** @brief Minimax value by SSS* with the default policies.
 *  @param tree The game tree.
 *  @param maximizing Whether the root player maximizes.
 *  @param resolution Minimum leaf gap.
 *  @param[out] out The converged result.
 *  @return As datamunge_algorithms_sss_star_run(); DATAMUNGE_RUNTIME_ERROR ("SSS: unresolved probe cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sss_star(const datamunge_algorithms_GameTree* tree,
                                                               bool maximizing, double resolution,
                                                               datamunge_algorithms_GameResult* out);

/** @brief The seeded fixture tree: MT19937 (32-bit) draws 2..4 children per internal node and leaf
 *         values (r % 21) - 10, generated depth first.
 *  @param depth Depth 0..10.
 *  @param seed Engine seed.
 *  @param max_nodes Generated-node cap (0 disables).
 *  @param[out] out The tree (release with datamunge_algorithms_GameTree_free()); untouched on error.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SSS: fixture depth"); DATAMUNGE_LENGTH_ERROR
 *          ("SSS: fixture nodes"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sss_example_tree(int depth, uint32_t seed, size_t max_nodes,
                                                                       datamunge_algorithms_GameTree* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SSS_STAR_H */
