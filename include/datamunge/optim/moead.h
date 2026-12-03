/** @file moead.h
 *  @brief MOEA/D: decomposition-based multi-objective evolution (Zhang and Li, 2007) with
 *         Das-Dennis weights, Tchebycheff or weighted-sum scalarization, SBX crossover and
 *         polynomial mutation, and an optional offspring/replacement trace.
 *
 *  Draws come from an MT19937-64 engine seeded with options.seed: initial points use
 *  datamunge_random_uniform01, parent slots datamunge_random_uniform_u64. Neighborhoods are the
 *  T nearest weights by a stable sort of squared distances (ties keep index order).
 *
 *  The objective is a datamunge_optim_MultiObjectiveFunction (datamunge/optim/function_types.h).
 *
 *  C++: datamunge/optim/moead.hpp wraps this API (MOEAD::optimize, MOEAD::trace). The ZDT1 helpers
 *  declared there belong to optim/moead_examples.
 */
#ifndef DATAMUNGE_OPTIM_MOEAD_H
#define DATAMUNGE_OPTIM_MOEAD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Solver configuration (C++ defaults: 100, 250, 20, "tchebycheff", 0.9, 20, -1, 20, 42). */
typedef struct datamunge_optim_MOEADOptions {
  size_t population_size;     /**< Requested lattice size, 2..1000000. */
  size_t max_generations;     /**< Sequential sweeps. */
  size_t neighborhood_size;   /**< Requested neighborhood size (includes self). */
  const char* decomposition;  /**< "tchebycheff" or "weighted_sum" (not NUL-terminated necessarily). */
  size_t decomposition_size;  /**< Length of @c decomposition. */
  double crossover_rate;      /**< SBX probability in [0, 1]. */
  double eta_crossover;       /**< SBX distribution index >= 0. */
  double mutation_rate;       /**< Negative selects 1/n; else a probability in [0, 1]. */
  double eta_mutation;        /**< Polynomial mutation index >= 0. */
  uint64_t seed;              /**< MT19937-64 seed. */
} datamunge_optim_MOEADOptions;

/** @brief One neighbor update decision. */
typedef struct datamunge_optim_MOEADReplacement {
  size_t neighbor;        /**< Neighbor slot. */
  double incumbent_score; /**< Incumbent scalarization. */
  double child_score;     /**< Child scalarization. */
  int replaced;           /**< child_score <= incumbent_score. */
} datamunge_optim_MOEADReplacement;

/** @brief One offspring step header (its vectors live in the result's flat arrays). */
typedef struct datamunge_optim_MOEADStep {
  size_t generation; /**< Zero-based sweep. */
  size_t subproblem; /**< Visited slot. */
  size_t parent_a;   /**< First parent slot. */
  size_t parent_b;   /**< Second parent slot. */
} datamunge_optim_MOEADStep;

/** @brief Final population and front; with tracing also every intermediate record. Arrays are
 *  row-major (rows of n coordinates or m objectives). Release with datamunge_optim_MOEADResult_free(). */
typedef struct datamunge_optim_MOEADResult {
  size_t n;                  /**< Decision dimension. */
  size_t m;                  /**< Objective count. */
  size_t population;         /**< Actual lattice size (Npop). */
  size_t neighborhood;       /**< Effective neighborhood size T. */
  double* final_x;           /**< Npop x n final coordinates. */
  double* final_f;           /**< Npop x m final objectives. */
  size_t* front;             /**< Indices of the non-dominated final slots, ascending. */
  size_t front_count;        /**< Their number. */
  double* probe_x;           /**< Trace: n probe coordinates. */
  double* probe_f;           /**< Trace: m probe objectives. */
  double* weights;           /**< Trace: Npop x m weights. */
  size_t* neighbors;         /**< Trace: Npop x T neighbor slots. */
  double* initial_x;         /**< Trace: Npop x n initial coordinates. */
  double* initial_f;         /**< Trace: Npop x m initial objectives. */
  double* initial_ideal;     /**< Trace: m initial ideal. */
  datamunge_optim_MOEADStep* steps;              /**< Trace: step headers. */
  size_t step_count;                             /**< Trace: number of steps. */
  double* step_child_x;                          /**< Trace: step_count x n children. */
  double* step_child_f;                          /**< Trace: step_count x m child objectives. */
  double* step_ideal;                            /**< Trace: step_count x m ideals after each child. */
  datamunge_optim_MOEADReplacement* replacements; /**< Trace: step_count x T decisions. */
  double* final_ideal;       /**< Trace: m final ideal. */
  size_t evaluations;        /**< Trace: callback calls. */
  size_t captured_entries;   /**< Trace: admitted capture units. */
} datamunge_optim_MOEADResult;

/** @brief Returns the default options ("tchebycheff"). */
DATAMUNGE_C_API datamunge_optim_MOEADOptions datamunge_optim_MOEADOptions_default(void);

/** @brief Runs MOEA/D on the box [lower, upper].
 *  @param function Objective table (evaluate must be non-NULL).  @param lower Lower bounds.  @param upper Upper bounds.
 *  @param n Number of bounds (both arrays).  @param upper_size Length of @p upper (checked against n).
 *  @param options Configuration (NULL for defaults).  @param trace Nonzero to record the history.
 *  @param max_entries Trace quota; zero disables.  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (bounds, decomposition, population, variation
 *          options, NULL callback, objective count or shape); DATAMUNGE_LENGTH_ERROR (population/objective caps,
 *          evaluation count overflow, "MOEAD: capture quota exceeded"); DATAMUNGE_DOMAIN_ERROR
 *          ("MOEAD: nonfinite objective"); DATAMUNGE_OVERFLOW ("MOEAD: variation left finite bounds",
 *          "MOEAD: scalarization overflow"); the callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_moead_run(const datamunge_optim_MultiObjectiveFunction* function,
                                                           const double* lower, size_t n, const double* upper,
                                                           size_t upper_size,
                                                           const datamunge_optim_MOEADOptions* options, int trace,
                                                           size_t max_entries, datamunge_optim_MOEADResult* out);

/** @brief Releases every array of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_optim_MOEADResult_free(datamunge_optim_MOEADResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_MOEAD_H */
