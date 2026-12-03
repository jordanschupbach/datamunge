/** @file tournament_selection.h
 *  @brief Tournament selection with replacement, xorshift modulo draws and first-on-tie winners.
 *
 *  Each of n tournaments draws k contestants as SelRng words modulo the population size; a later
 *  contestant replaces the current best only with strictly greater fitness.
 *
 *  C++: datamunge/algorithms/tournament_selection.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_TOURNAMENT_SELECTION_H
#define DATAMUNGE_ALGORITHMS_TOURNAMENT_SELECTION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Size policies; zero disables a cap (C++ defaults 1000000, 1000000, 100000000, 1000000). */
typedef struct datamunge_algorithms_TournamentOptions {
  size_t max_population;  /**< Fitness count cap. */
  size_t max_picks;       /**< Selected-parent count cap. */
  size_t max_contestants; /**< n*k draw cap. */
  size_t max_records;     /**< Captured contestant event cap. */
} datamunge_algorithms_TournamentOptions;

/** @brief One contestant draw (trace only). */
typedef struct datamunge_algorithms_TournamentStep {
  size_t pick;       /**< Tournament index. */
  int round;         /**< Contestant position 0..k-1. */
  uint64_t raw_word; /**< xorshift word before reduction. */
  size_t candidate;  /**< raw_word modulo the population size. */
  size_t before;     /**< Best before the comparison (candidate for round 0). */
  size_t after;      /**< Best after this contestant. */
} datamunge_algorithms_TournamentStep;

/** @brief Winners and diagnostics. Release with datamunge_algorithms_TournamentRun_free(). */
typedef struct datamunge_algorithms_TournamentRun {
  size_t* indices;           /**< Winners in output order (pick_count entries). */
  size_t pick_count;         /**< Number of tournaments. */
  size_t population;         /**< Population size m. */
  size_t* counts;            /**< Wins per row (m entries). */
  size_t* contestant_counts; /**< Participations per row (m entries). */
  size_t random_words;       /**< Raw draws. */
  size_t comparisons;        /**< Strict fitness comparisons. */
  datamunge_algorithms_TournamentStep* steps; /**< Draw events (trace only). */
  size_t step_count;                          /**< Number of steps. */
} datamunge_algorithms_TournamentRun;

/** @brief Returns the default policies. */
DATAMUNGE_C_API datamunge_algorithms_TournamentOptions datamunge_algorithms_TournamentOptions_default(void);

/** @brief Runs @p n tournaments of size @p k.
 *  @param fitness Finite fitness values.  @param m Their number.  @param n Tournaments (>= 0).
 *  @param k Contestants per tournament (> 0).  @param seed SelRng seed.
 *  @param options Policies (NULL for defaults).  @param capture Nonzero to record draws.
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("tournament counts", "tournament finite
 *          fitness", "tournament empty population"); DATAMUNGE_LENGTH_ERROR ("tournament geometry",
 *          "tournament complete draws", "tournament capture geometry"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tournament_run(
    const double* fitness, size_t m, int n, int k, uint64_t seed, const datamunge_algorithms_TournamentOptions* options,
    int capture, datamunge_algorithms_TournamentRun* out);

/** @brief Releases everything @p run owns (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_TournamentRun_free(datamunge_algorithms_TournamentRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TOURNAMENT_SELECTION_H */
