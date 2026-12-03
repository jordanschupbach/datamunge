/** @file nsga2.h
 *  @brief NSGA-II (Deb et al., 2002): fast non-dominated sorting, crowding distance, binary
 *         crowded tournaments, SBX crossover, polynomial mutation and finite-capacity survival,
 *         with optional complete dominance/crowding/tournament/survival histories.
 *
 *  Draws come from an MT19937-64 engine seeded with options.seed: initial points use
 *  datamunge_random_uniform01, tournament slots datamunge_random_uniform_u64, variation the shared
 *  datamunge_optim_sbx_crossover / datamunge_optim_polynomial_mutation. Crowding orders and the
 *  survival truncation use a stable sort (equal values keep front order).
 *
 *  The objective is a datamunge_optim_MultiObjectiveFunction (datamunge/optim/function_types.h).
 *  Point cohorts are passed as arrays of row pointers plus their lengths; coordinates are
 *  metadata of the ranking helpers and may be NULL (all points without coordinates).
 *
 *  C++: datamunge/optim/nsga2.hpp wraps this API (NSGA2, nsga2_rank, nsga2_rank_trace,
 *  nsga2_survival_trace, nsga2_demo_points, nsga2_truncation_points, nsga2_sorted_front).
 */
#ifndef DATAMUNGE_OPTIM_NSGA2_H
#define DATAMUNGE_OPTIM_NSGA2_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Solver configuration (C++ NSGA2Options; defaults 100, 250, 0.9, 15, -1, 20, 42). */
typedef struct datamunge_optim_NSGA2Options {
  size_t   population_size; /**< Requested population; 0/1 become 2, odd values round up, cap 1000000. */
  size_t   max_generations; /**< Offspring/survival generations; zero ranks the initial population only. */
  double   crossover_rate;  /**< SBX probability in [0, 1]. */
  double   eta_crossover;   /**< SBX distribution index >= 0. */
  double   mutation_rate;   /**< Negative selects 1/n; otherwise a probability <= 1. */
  double   eta_mutation;    /**< Polynomial mutation index >= 0. */
  uint64_t seed;            /**< MT19937-64 seed. */
} datamunge_optim_NSGA2Options;

/** @brief Work counters (C++ NSGA2Work). */
typedef struct datamunge_optim_NSGA2Work {
  size_t evaluations;             /**< Objective callbacks. */
  size_t ranking_passes;          /**< Non-dominated sorting calls. */
  size_t ranking_pairs;           /**< Unordered pairs inspected. */
  size_t ranking_dominance_calls; /**< Dominance tests (1 or 2 per pair). */
  size_t crowding_sorts;          /**< Objective-order sorts of processed fronts. */
  size_t crowding_gaps;           /**< Interior normalized-gap additions. */
  size_t tournaments;             /**< Binary tournaments. */
  size_t offspring_pairs;         /**< Parent/SBX/mutation pairs. */
} datamunge_optim_NSGA2Work;

/** @brief One unordered pair decision (C++ NSGA2DominancePair). */
typedef struct datamunge_optim_NSGA2DominancePair {
  size_t first;    /**< Index p. */
  size_t second;   /**< Index q > p. */
  int    relation; /**< -1 first dominates, +1 second dominates, 0 neither. */
  size_t calls;    /**< Dominance tests made (1 or 2). */
} datamunge_optim_NSGA2DominancePair;

/** @brief One crowding sort (C++ NSGA2CrowdingOrder); its IDs are order_ids[offset, offset + count). */
typedef struct datamunge_optim_NSGA2CrowdingOrder {
  size_t front;     /**< Front index. */
  size_t objective; /**< Objective index. */
  size_t offset;    /**< First ID in the trace's order_ids. */
  size_t count;     /**< Number of IDs. */
  double range;     /**< Maximum minus minimum objective value. */
} datamunge_optim_NSGA2CrowdingOrder;

/** @brief Ranks, processed-front crowding and the front partition of a cohort (C++ NSGA2Ranking).
 *
 *  @c x / @c f hold the points (count x n, count x m) for optimizer cohorts; the ranking helpers
 *  leave them NULL (the points are the caller's input). Front r is
 *  front_ids[front_offsets[r], front_offsets[r + 1]). */
typedef struct datamunge_optim_NSGA2Ranking {
  size_t                    count;             /**< Number of points. */
  size_t                    n;                 /**< Coordinates per point in @c x. */
  size_t                    m;                 /**< Objectives per point in @c f. */
  double*                   x;                 /**< Optimizer cohorts: count x n coordinates; else NULL. */
  double*                   f;                 /**< Optimizer cohorts: count x m objectives; else NULL. */
  size_t*                   ranks;             /**< Zero-based rank per point. */
  double*                   crowding;          /**< Crowding per point; 0 where not assigned. */
  unsigned char*            crowding_assigned; /**< 1 where the point's front was processed. */
  size_t                    front_count;       /**< Number of fronts. */
  size_t*                   front_offsets;     /**< front_count + 1 offsets into front_ids. */
  size_t*                   front_ids;         /**< Point IDs of all fronts in discovery order. */
  datamunge_optim_NSGA2Work work;              /**< Ranking/crowding work of this cohort. */
} datamunge_optim_NSGA2Ranking;

/** @brief Ranking plus its pair and crowding-order history (C++ NSGA2RankingTrace). */
typedef struct datamunge_optim_NSGA2RankingTrace {
  datamunge_optim_NSGA2Ranking        ranking;          /**< The ranking snapshot. */
  datamunge_optim_NSGA2DominancePair* pairs;            /**< Pair decisions in p-then-q order. */
  size_t                              pair_count;       /**< Their number. */
  datamunge_optim_NSGA2CrowdingOrder* orders;           /**< Crowding sorts in processing order. */
  size_t                              order_count;      /**< Their number. */
  size_t*                             order_ids;        /**< IDs of all orders, concatenated. */
  size_t                              captured_entries; /**< Units charged by this history. */
} datamunge_optim_NSGA2RankingTrace;

/** @brief Ranking trace plus capacity-limited survivors (C++ NSGA2SurvivalTrace). */
typedef struct datamunge_optim_NSGA2SurvivalTrace {
  datamunge_optim_NSGA2RankingTrace combined;         /**< Ranking and the crowding fronts needed. */
  size_t*                           selected;         /**< Survivor IDs in selection order. */
  size_t                            selected_count;   /**< Their number. */
  size_t                            captured_entries; /**< Units charged in total. */
} datamunge_optim_NSGA2SurvivalTrace;

/** @brief One binary tournament (C++ NSGA2Tournament). */
typedef struct datamunge_optim_NSGA2Tournament {
  size_t first;           /**< First drawn slot. */
  size_t second;          /**< Second drawn slot (with replacement). */
  size_t winner;          /**< Lower rank, then strictly larger crowding; ties choose second. */
  size_t rank_first;      /**< Rank of the first slot. */
  size_t rank_second;     /**< Rank of the second slot. */
  double crowding_first;  /**< Crowding of the first slot. */
  double crowding_second; /**< Crowding of the second slot. */
} datamunge_optim_NSGA2Tournament;

/** @brief One offspring pair (C++ NSGA2ParentPair). */
typedef struct datamunge_optim_NSGA2ParentPair {
  size_t first_parent;  /**< First winning parent slot. */
  size_t second_parent; /**< Second winning parent slot. */
  size_t first_child;   /**< First child's combined-pool index (>= N). */
  size_t second_child;  /**< Second child's combined-pool index. */
} datamunge_optim_NSGA2ParentPair;

/** @brief One generation's history (C++ NSGA2GenerationTrace). */
typedef struct datamunge_optim_NSGA2GenerationTrace {
  datamunge_optim_NSGA2Tournament*  tournaments;      /**< Tournaments in draw order. */
  size_t                            tournament_count; /**< Their number. */
  datamunge_optim_NSGA2ParentPair*  parents;          /**< Offspring pairs. */
  size_t                            parent_count;     /**< Their number. */
  datamunge_optim_NSGA2RankingTrace combined;         /**< Parents-then-offspring ranking (x/f set). */
  size_t*                           selected;         /**< Next-parent combined-pool IDs. */
  size_t                            selected_count;   /**< Their number. */
} datamunge_optim_NSGA2GenerationTrace;

/** @brief Final population, front and work (C++ NSGA2Run). Release with datamunge_optim_NSGA2Run_free(). */
typedef struct datamunge_optim_NSGA2Run {
  size_t                    n;                    /**< Decision dimension. */
  size_t                    effective_population; /**< Even population N after rounding. */
  size_t                    objectives;           /**< Objective count m fixed by the first callback. */
  double*                   population_x;         /**< N x n final coordinates, selected order. */
  double*                   population_f;         /**< N x m final objectives. */
  size_t*                   front;                /**< Non-dominated population slots, ascending. */
  size_t                    front_count;          /**< Their number. */
  datamunge_optim_NSGA2Work work;                 /**< Work counters. */
} datamunge_optim_NSGA2Run;

/** @brief Complete optimizer history (C++ NSGA2Trace without the options/bounds/run copies).
 *  Release with datamunge_optim_NSGA2Trace_free(). */
typedef struct datamunge_optim_NSGA2Trace {
  datamunge_optim_NSGA2RankingTrace     initial;          /**< Initial population ranking (x/f set). */
  datamunge_optim_NSGA2GenerationTrace* generations;      /**< One record per generation. */
  size_t                                generation_count; /**< Their number. */
  size_t                                captured_entries; /**< Units charged in total. */
} datamunge_optim_NSGA2Trace;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_optim_NSGA2Options datamunge_optim_NSGA2Options_default(void);

/** @brief Ranks a cohort and assigns crowding on every front.
 *  @param objectives Row pointers of the objective vectors.  @param objective_sizes Their lengths.
 *  @param coordinates Row pointers of the coordinates (validated only), or NULL.
 *  @param coordinate_sizes Their lengths (ignored when @p coordinates is NULL).
 *  @param count Number of points.  @param out Receives the ranking (x/f NULL; zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("NSGA-II ranking: complete cohort cap");
 *          DATAMUNGE_INVALID_ARGUMENT (objective count, mismatch, nonfinite values);
 *          DATAMUNGE_OVERFLOW (nonfinite crowding range/gap); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_nsga2_rank(const double* const* objectives,
                                                            const size_t* objective_sizes,
                                                            const double* const* coordinates,
                                                            const size_t* coordinate_sizes, size_t count,
                                                            datamunge_optim_NSGA2Ranking* out);

/** @brief As datamunge_optim_nsga2_rank() with the pair/order history.
 *  @param max_entries Capture quota; zero disables.
 *  @return Also DATAMUNGE_LENGTH_ERROR ("NSGA-II: actual capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_nsga2_rank_trace(const double* const* objectives,
                                                                  const size_t* objective_sizes,
                                                                  const double* const* coordinates,
                                                                  const size_t* coordinate_sizes, size_t count,
                                                                  size_t max_entries,
                                                                  datamunge_optim_NSGA2RankingTrace* out);

/** @brief Ranks a cohort, crowds the fronts survival needs and selects @p keep survivors.
 *  @param keep Survivor capacity 0..count.  @param max_entries Capture quota; zero disables.
 *  @return As datamunge_optim_nsga2_rank_trace(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("NSGA-II survival: capacity exceeds input pool"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_nsga2_survival_trace(
    const double* const* objectives, const size_t* objective_sizes, const double* const* coordinates,
    const size_t* coordinate_sizes, size_t count, size_t keep, size_t max_entries,
    datamunge_optim_NSGA2SurvivalTrace* out);

/** @brief Runs NSGA-II on the box [lower, upper].
 *  @param function Objective table.  @param lower Lower bounds.  @param n Their number.
 *  @param upper Upper bounds.  @param upper_size Length of @p upper (checked against n).
 *  @param options Configuration (NULL for defaults).  @param max_entries Trace quota; zero disables.
 *  @param out Receives the result (zeroed on failure).
 *  @param trace Receives the history, or NULL for none (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (bounds, rates/indices, NULL callback);
 *          DATAMUNGE_LENGTH_ERROR (population cap, count geometry/overflow, capture quota);
 *          DATAMUNGE_DOMAIN_ERROR (objective count/values); DATAMUNGE_OVERFLOW (variation
 *          coordinates, crowding arithmetic); the callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_nsga2_run(const datamunge_optim_MultiObjectiveFunction* function,
                                                           const double* lower, size_t n, const double* upper,
                                                           size_t upper_size,
                                                           const datamunge_optim_NSGA2Options* options,
                                                           size_t max_entries, datamunge_optim_NSGA2Run* out,
                                                           datamunge_optim_NSGA2Trace* trace);

/** @brief Writes the six two-objective demo points A..F as 6 x 2 objectives. */
DATAMUNGE_C_API void datamunge_optim_nsga2_demo_points(double objectives[12]);

/** @brief Writes six mutually non-dominated collinear points as 6 x 2 objectives. */
DATAMUNGE_C_API void datamunge_optim_nsga2_truncation_points(double objectives[12]);

/** @brief Stable presentation order of points by first objective.
 *  @param objectives Row pointers.  @param objective_sizes Their lengths.
 *  @param coordinates Row pointers or NULL.  @param coordinate_sizes Their lengths.
 *  @param count Number of points.  @param order Receives @p count indices.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("NSGA-II presentation: missing objective",
 *          "... nonfinite objective", "... nonfinite coordinates"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_nsga2_sorted_front(const double* const* objectives,
                                                                    const size_t* objective_sizes,
                                                                    const double* const* coordinates,
                                                                    const size_t* coordinate_sizes, size_t count,
                                                                    size_t* order);

/** @brief Releases a ranking's arrays (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_optim_NSGA2Ranking_free(datamunge_optim_NSGA2Ranking* ranking);
/** @brief Releases a ranking trace's arrays (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_optim_NSGA2RankingTrace_free(datamunge_optim_NSGA2RankingTrace* trace);
/** @brief Releases a survival trace's arrays (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_optim_NSGA2SurvivalTrace_free(datamunge_optim_NSGA2SurvivalTrace* trace);
/** @brief Releases a run's arrays (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_optim_NSGA2Run_free(datamunge_optim_NSGA2Run* run);
/** @brief Releases an optimizer history (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_optim_NSGA2Trace_free(datamunge_optim_NSGA2Trace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_NSGA2_H */
