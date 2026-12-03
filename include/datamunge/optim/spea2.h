/** @file spea2.h
 *  @brief SPEA2 (Zitzler, Laumanns and Thiele, 2001): strength/raw fitness with k-th nearest
 *         neighbor density, archive fill or truncation, binary tournaments, SBX crossover and
 *         polynomial mutation, with optional scored-pool histories.
 *
 *  Draws come from an MT19937-64 engine seeded with options.seed: initial points use
 *  datamunge_random_uniform01 (mapped with a monotone lerp), tournament slots
 *  datamunge_random_uniform_u64, variation the shared datamunge_optim_sbx_crossover /
 *  datamunge_optim_polynomial_mutation.
 *
 *  The objective is a datamunge_optim_MultiObjectiveFunction (datamunge/optim/function_types.h).
 *
 *  C++: datamunge/optim/spea2.hpp wraps this API (SPEA2, spea2_select_trace).
 */
#ifndef DATAMUNGE_OPTIM_SPEA2_H
#define DATAMUNGE_OPTIM_SPEA2_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls and work policies (C++ SPEA2Options; defaults 100, 0, 250, 0.9, 15, -1, 20, 42,
 *         2000, 1000000, 100000000, 1000000000, 5000000). Zero disables a policy. */
typedef struct datamunge_optim_SPEA2Options {
  size_t   population_size;     /**< Requested population, effective minimum 2. */
  size_t   archive_size;        /**< Archive size; 0 uses the effective population. */
  size_t   max_generations;     /**< Archive-selection generations. */
  double   crossover_rate;      /**< SBX probability in [0, 1]. */
  double   eta_crossover;       /**< SBX distribution index > 0. */
  double   mutation_rate;       /**< Negative selects 1/n; otherwise a probability <= 1. */
  double   eta_mutation;        /**< Polynomial mutation index > 0. */
  uint64_t seed;                /**< MT19937-64 seed. */
  size_t   max_pool_size;       /**< Population plus archive bound. */
  size_t   max_evaluations;     /**< Objective callbacks. */
  size_t   max_dominance_tests; /**< Ordered-pair dominance tests. */
  size_t   max_distance_calls;  /**< Objective distances. */
  size_t   max_history_values;  /**< Captured records, values and indices. */
} datamunge_optim_SPEA2Options;

/** @brief Scores of one pool member (C++ SPEA2Candidate without its vectors). */
typedef struct datamunge_optim_SPEA2Candidate {
  double fitness;    /**< raw + density. */
  size_t strength;   /**< Pool points it strictly dominates. */
  double raw;        /**< Sum of the strengths of its dominators. */
  double density;    /**< 1 / (sigma_k + 2). */
  size_t pool_index; /**< Position in the pool. */
} datamunge_optim_SPEA2Candidate;

/** @brief One generation's scored pool and selection (C++ SPEA2Generation). Pool vectors are
 *         row-major (pool_count x n coordinates, pool_count x m objectives). */
typedef struct datamunge_optim_SPEA2Generation {
  size_t                          generation;      /**< Zero-based generation. */
  size_t                          evaluations;     /**< Callbacks before this selection. */
  datamunge_optim_SPEA2Candidate* pool;            /**< Scores, population first then archive. */
  double*                         pool_x;          /**< Coordinates of the pool. */
  double*                         pool_f;          /**< Objectives of the pool. */
  size_t                          pool_count;      /**< Pool size. */
  size_t*                         selected;        /**< Retained pool indices in archive order. */
  size_t                          selected_count;  /**< Their number. */
  size_t*                         truncated;       /**< Removed pool indices in deletion order. */
  size_t                          truncated_count; /**< Their number. */
} datamunge_optim_SPEA2Generation;

/** @brief Final front, work and optional history (C++ SPEA2Run). Release with
 *         datamunge_optim_SPEA2Run_free(). */
typedef struct datamunge_optim_SPEA2Run {
  size_t                           n;                /**< Decision dimension. */
  size_t                           m;                /**< Objective count (0 before any callback). */
  double*                          front_x;          /**< front_count x n coordinates. */
  double*                          front_f;          /**< front_count x m objectives. */
  size_t                           front_count;      /**< Non-dominated final archive members. */
  size_t                           evaluations;      /**< Objective callbacks. */
  size_t                           dominance_tests;  /**< Fitness dominance tests. */
  size_t                           distance_calls;   /**< Density/truncation distances. */
  size_t                           archive_removals; /**< Truncation deletions. */
  datamunge_optim_SPEA2Generation* generations;      /**< Captured generations (trace only). */
  size_t                           generation_count; /**< Their number. */
} datamunge_optim_SPEA2Run;

/** @brief Scored pool and selection of spea2_select_trace (C++ SPEA2Selection). Release with
 *         datamunge_optim_SPEA2Selection_free(). */
typedef struct datamunge_optim_SPEA2Selection {
  datamunge_optim_SPEA2Candidate* pool;            /**< Scores in input order. */
  size_t                          pool_count;      /**< Pool size. */
  size_t*                         selected;        /**< Retained indices. */
  size_t                          selected_count;  /**< Their number. */
  size_t*                         truncated;       /**< Removed indices in deletion order. */
  size_t                          truncated_count; /**< Their number. */
  size_t                          dominance_tests; /**< Fitness dominance tests. */
  size_t                          distance_calls;  /**< Density/truncation distances. */
} datamunge_optim_SPEA2Selection;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_optim_SPEA2Options datamunge_optim_SPEA2Options_default(void);

/** @brief Scores a complete objective pool and selects an archive of at most @p capacity.
 *  @param objectives Row pointers.  @param sizes Their lengths.  @param count Pool size.
 *  @param capacity Positive archive size.  @param options Policies (NULL for defaults; the
 *  evolutionary controls are ignored).  @param out Receives the selection (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SPEA2: archive capacity",
 *          "SPEA2: objective dimension", "SPEA2: finite objectives"); DATAMUNGE_LENGTH_ERROR
 *          (pool, work and history policies); DATAMUNGE_OVERFLOW ("SPEA2: objective distance",
 *          "SPEA2: fitness"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_spea2_select_trace(const double* const* objectives,
                                                                    const size_t* sizes, size_t count,
                                                                    size_t capacity,
                                                                    const datamunge_optim_SPEA2Options* options,
                                                                    datamunge_optim_SPEA2Selection* out);

/** @brief Runs SPEA2 on the box [lower, upper].
 *  @param function Objective table.  @param lower Lower bounds.  @param n Their number.
 *  @param upper Upper bounds.  @param upper_size Length of @p upper (checked against n).
 *  @param options Controls (NULL for defaults).  @param capture Nonzero to record generations.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (controls, bounds, objective shape, NULL
 *          callback); DATAMUNGE_LENGTH_ERROR (pool geometry, work and history policies);
 *          DATAMUNGE_OVERFLOW (offspring bounds, distances, fitness); the callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_spea2_run(const datamunge_optim_MultiObjectiveFunction* function,
                                                           const double* lower, size_t n, const double* upper,
                                                           size_t upper_size,
                                                           const datamunge_optim_SPEA2Options* options, int capture,
                                                           datamunge_optim_SPEA2Run* out);

/** @brief Releases a run's arrays (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_optim_SPEA2Run_free(datamunge_optim_SPEA2Run* run);
/** @brief Releases a selection's arrays (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_optim_SPEA2Selection_free(datamunge_optim_SPEA2Selection* selection);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_SPEA2_H */
