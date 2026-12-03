/** @file karger.h
 *  @brief Seeded Karger random-contraction minimum cut with contraction and trial capture.
 *
 *  Trials draw raw MT19937-64 words (bit-identical to std::mt19937_64) and reject biased words
 *  before reducing modulo the crossing-edge count.
 *
 *  C++: datamunge/algorithms/karger.hpp wraps this API (datamunge::algorithms::karger_min_cut,
 *  karger_trace).
 *
 *  Reference: D. R. Karger (1993), Global min-cuts in RNC, and other ramifications of a simple
 *  min-cut algorithm, SODA, 21-30.
 */
#ifndef DATAMUNGE_ALGORITHMS_KARGER_H
#define DATAMUNGE_ALGORITHMS_KARGER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One undirected edge (layout of std::pair<size_t, size_t>). */
typedef struct datamunge_algorithms_KargerEdge {
  size_t first;  /**< One endpoint. */
  size_t second; /**< Other endpoint. */
} datamunge_algorithms_KargerEdge;

/** @brief Best cut and its sorted sides. Release with datamunge_algorithms_MinCutResult_free(). */
typedef struct datamunge_algorithms_MinCutResult {
  size_t cut_size;    /**< Crossing edges with multiplicity. */
  size_t* side_a;     /**< Sorted side containing vertex 0. */
  size_t side_a_size; /**< Side A size. */
  size_t* side_b;     /**< Sorted complementary side. */
  size_t side_b_size; /**< Side B size. */
} datamunge_algorithms_MinCutResult;

/** @brief Ceilings (zero disables each; C++ defaults 1000000). */
typedef struct datamunge_algorithms_KargerOptions {
  size_t max_input_records;   /**< Vertices + edges ceiling. */
  size_t max_trials;          /**< Effective trial ceiling. */
  size_t max_history_records; /**< Captured record ceiling (n + 1 per merge or trial). */
} datamunge_algorithms_KargerOptions;

/** @brief Operation counts. */
typedef struct datamunge_algorithms_KargerWork {
  size_t trials;                /**< Completed trials. */
  size_t contractions;          /**< Component merges. */
  size_t candidate_edge_checks; /**< Edge inspections building crossing lists. */
  size_t cut_edge_checks;       /**< Edge inspections counting cuts. */
  size_t random_draws;          /**< MT19937-64 outputs, rejections included. */
} datamunge_algorithms_KargerWork;

/** @brief One contraction; its labels are trace.step_labels[index * vertex_count ...]. */
typedef struct datamunge_algorithms_KargerStep {
  size_t trial;          /**< Trial id. */
  size_t groups_before;  /**< Components before the merge. */
  size_t groups_after;   /**< Components after the merge. */
  size_t crossing_count; /**< Candidate list size. */
  size_t chosen_rank;    /**< Accepted rank in the list. */
  size_t edge_index;     /**< Selected original edge id. */
  uint64_t accepted_word; /**< Accepted MT19937-64 output. */
  size_t draw_count;     /**< Words consumed, rejections included. */
} datamunge_algorithms_KargerStep;

/** @brief One trial; its sides are trace.trial_sides[index * vertex_count ...] (side A then side B). */
typedef struct datamunge_algorithms_KargerTrial {
  size_t cut_size;    /**< Crossing multiplicity. */
  size_t groups;      /**< Terminal group count. */
  size_t first_step;  /**< First contraction record of the trial. */
  size_t step_count;  /**< Contractions in the trial. */
  bool best_changed;  /**< Strict best update (true on the first trial). */
  size_t side_a_size; /**< Side A size; side B has vertex_count - side_a_size entries. */
} datamunge_algorithms_KargerTrial;

/** @brief Complete run. Release with datamunge_algorithms_KargerTrace_free(). */
typedef struct datamunge_algorithms_KargerTrace {
  datamunge_algorithms_MinCutResult result; /**< First best partition. */
  size_t vertex_count;                      /**< Vertices. */
  size_t effective_trials;                  /**< Requested or automatic trial count. */
  uint64_t seed;                            /**< MT19937-64 seed. */
  datamunge_algorithms_KargerWork work;     /**< Operation counts. */
  datamunge_algorithms_KargerStep* steps;   /**< Contractions. */
  size_t step_count;                        /**< Number of contractions. */
  size_t* step_labels;                      /**< step_count * vertex_count minimum-id labels. */
  datamunge_algorithms_KargerTrial* trials; /**< Trials. */
  size_t trial_count;                       /**< Number of trials. */
  size_t* trial_sides;                      /**< trial_count * vertex_count sorted side entries. */
} datamunge_algorithms_KargerTrace;

/** @brief Best cut over seeded random-contraction trials.
 *  @param vertex_count Vertices (at least two).
 *  @param edges Undirected edges (loops and parallel edges allowed).
 *  @param edge_count Number of edges.
 *  @param trials Trial count, or zero for n^2 ceil(ln n).
 *  @param seed MT19937-64 seed (C++ default 42).
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Karger endpoint", "Karger needs two vertices");
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_karger_min_cut(size_t vertex_count,
                                                                     const datamunge_algorithms_KargerEdge* edges,
                                                                     size_t edge_count, size_t trials, uint64_t seed,
                                                                     datamunge_algorithms_MinCutResult* out);

/** @brief Best cut with contraction and trial records.
 *  @param vertex_count Vertices (at least two).
 *  @param edges Undirected edges.
 *  @param edge_count Number of edges.
 *  @param trials Trial count, or zero for the automatic schedule.
 *  @param seed MT19937-64 seed.
 *  @param options Ceilings.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR ("Karger complete admission",
 *          "Karger complete history record", ...); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_karger_trace(size_t vertex_count,
                                                                   const datamunge_algorithms_KargerEdge* edges,
                                                                   size_t edge_count, size_t trials, uint64_t seed,
                                                                   datamunge_algorithms_KargerOptions options,
                                                                   datamunge_algorithms_KargerTrace* out);

/** @brief Releases a result's sides and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_MinCutResult_free(datamunge_algorithms_MinCutResult* result);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_KargerTrace_free(datamunge_algorithms_KargerTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_KARGER_H */
