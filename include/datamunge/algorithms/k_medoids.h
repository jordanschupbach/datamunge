/** @file k_medoids.h
 *  @brief k-medoids clustering (PAM-style full best-swap search from a random start) over
 *         Euclidean distances, with an optional record of every candidate swap and accepted state.
 *
 *  Points are given as row pointers plus their lengths, so ragged input is diagnosed here. The
 *  random start shuffles point indices with Fisher-Yates driven by MT19937-64 and
 *  datamunge_random_uniform_u64().
 *
 *  C++: datamunge/algorithms/k_medoids.hpp wraps this API.
 *
 *  Reference: L. Kaufman and P. J. Rousseeuw (1990), Finding Groups in Data, Wiley (PAM).
 */
#ifndef DATAMUNGE_ALGORITHMS_K_MEDOIDS_H
#define DATAMUNGE_ALGORITHMS_K_MEDOIDS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Clustering result. Release with datamunge_algorithms_KMedoidsResult_free(). */
typedef struct datamunge_algorithms_KMedoidsResult {
  size_t* medoids;    /**< k distinct point indices, slot order. */
  size_t k;           /**< Number of medoids. */
  size_t* assignment; /**< Nearest-medoid slot per point (first slot wins ties). */
  size_t n;           /**< Number of points. */
  double total_cost;  /**< Sequential sum of nearest distances. */
  size_t iterations;  /**< Committed improving swaps. */
} datamunge_algorithms_KMedoidsResult;

/** @brief Why the search stopped (C++ KMedoidsStop). */
typedef enum datamunge_algorithms_KMedoidsStop {
  DATAMUNGE_ALGORITHMS_K_MEDOIDS_NO_IMPROVEMENT = 0, /**< A full scan accepted no swap. */
  DATAMUNGE_ALGORITHMS_K_MEDOIDS_ITERATION_LIMIT = 1 /**< The iteration ceiling ended the loop. */
} datamunge_algorithms_KMedoidsStop;

/** @brief One candidate swap evaluation. */
typedef struct datamunge_algorithms_KMedoidsCandidate {
  size_t iteration; /**< Zero-based scan. */
  size_t slot;      /**< Medoid slot replaced in the proposal. */
  size_t point;     /**< Proposed non-medoid point. */
  double cost;      /**< Objective of the proposal. */
  int best_changed; /**< Nonzero when the proposal became the scan incumbent. */
} datamunge_algorithms_KMedoidsCandidate;

/** @brief Work counters. */
typedef struct datamunge_algorithms_KMedoidsWork {
  size_t distance_pairs;    /**< Point-pair distances computed. */
  size_t assignment_passes; /**< Full assignment evaluations. */
  size_t candidates;        /**< Candidate proposals evaluated. */
  size_t distance_lookups;  /**< Point-to-medoid matrix entries inspected. */
} datamunge_algorithms_KMedoidsWork;

/** @brief Result plus history (state s: medoids in state_medoids[s*k, (s+1)*k), assignment in
 *         state_assignments[s*n, (s+1)*n), objective state_costs[s]). Release with
 *         datamunge_algorithms_KMedoidsTrace_free(). The C++ trace also copies the input points. */
typedef struct datamunge_algorithms_KMedoidsTrace {
  datamunge_algorithms_KMedoidsResult result;         /**< Final result. */
  datamunge_algorithms_KMedoidsWork work;             /**< Work counters. */
  datamunge_algorithms_KMedoidsStop stop;             /**< Termination reason. */
  datamunge_algorithms_KMedoidsCandidate* candidates; /**< Candidate evaluations in order. */
  size_t candidate_count;                             /**< Number of candidates. */
  size_t* state_medoids;                              /**< state_count * k medoids. */
  size_t* state_assignments;                          /**< state_count * n assignments. */
  double* state_costs;                                /**< state_count objectives. */
  size_t state_count;                                 /**< Initialization plus accepted swaps. */
  size_t captured_entries;                            /**< Input-row + candidate + state records. */
} datamunge_algorithms_KMedoidsTrace;

/** @brief Clusters @p n points into @p k medoids.
 *  @param rows Row pointers.
 *  @param row_sizes Row lengths (all equal and positive).
 *  @param n Number of points.
 *  @param k Medoid count, 1..n.
 *  @param max_iterations Scan ceiling (C++ default 100).
 *  @param seed MT19937-64 seed of the random start.
 *  @param out Receives the result (zeroed first).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("medoids k", "medoids zero dimension", "medoids ragged",
 *          "medoids nonfinite"); DATAMUNGE_LENGTH_ERROR ("medoids matrix overflow", "medoids
 *          matrix size", "medoids count overflow"); DATAMUNGE_OVERFLOW ("medoids distance",
 *          "medoids objective"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_k_medoids(const double* const* rows, const size_t* row_sizes,
                                                                size_t n, size_t k, size_t max_iterations,
                                                                uint64_t seed, datamunge_algorithms_KMedoidsResult* out);

/** @brief datamunge_algorithms_k_medoids() recording candidates and accepted states.
 *  @param rows Row pointers.
 *  @param row_sizes Row lengths.
 *  @param n Number of points.
 *  @param k Medoid count.
 *  @param max_iterations Scan ceiling.
 *  @param seed Seed.
 *  @param max_entries Retained-record cap (0 disables; C++ default 1000000).
 *  @param max_distance_cells Cap on n * n (0 disables; C++ default 1000000).
 *  @param out Receives the trace (zeroed first).
 *  @return As datamunge_algorithms_k_medoids(), plus DATAMUNGE_LENGTH_ERROR ("medoids matrix
 *          quota", "medoids trace quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_k_medoids_trace(const double* const* rows,
                                                                      const size_t* row_sizes, size_t n, size_t k,
                                                                      size_t max_iterations, uint64_t seed,
                                                                      size_t max_entries, size_t max_distance_cells,
                                                                      datamunge_algorithms_KMedoidsTrace* out);

/** @brief Releases a result (accepts NULL) and zeroes it.
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_KMedoidsResult_free(datamunge_algorithms_KMedoidsResult* result);

/** @brief Releases a trace (accepts NULL) and zeroes it.
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_KMedoidsTrace_free(datamunge_algorithms_KMedoidsTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_K_MEDOIDS_H */
