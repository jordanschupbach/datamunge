/** @file genetic_algorithm.h
 *  @brief Real-coded genetic algorithm: tournament/roulette/rank selection, single-point/
 *         uniform/blend crossover, Gaussian mutation and elitism.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): uniform01() for U(0, 1), 0 + sd * normal() for N(0, sd), uniform_u64() for
 *  indices and a cumulative-weight roulette (uniform01() * total) for roulette/rank selection;
 *  ranks use a stable merge sort.
 *  C++: datamunge/optim/genetic_algorithm.hpp (GeneticAlgorithm) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_GENETIC_ALGORITHM_H
#define DATAMUNGE_OPTIM_GENETIC_ALGORITHM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of GeneticAlgorithm (C++ GAOptions). */
typedef struct datamunge_optim_GAOptions {
  size_t population_size;  /**< Population size, at least 2. Default 100. */
  size_t max_generations;  /**< Maximum generations. Default 500. */
  double crossover_rate;   /**< Crossover probability. Default 0.8. */
  double mutation_rate;    /**< Per-gene mutation probability. Default 0.1. */
  double mutation_std_dev; /**< Mutation SD as a fraction of the bounds width. Default 0.1. */
  datamunge_text
         selection_strategy; /**< "tournament", "roulette" or "rank". Default "tournament". */
  size_t tournament_size;    /**< Tournament candidates. Default 3. */
  datamunge_text crossover_strategy; /**< "single_point", "uniform" or "blend". Default "blend". */
  double         blend_alpha;        /**< BLX-alpha expansion. Default 0.5. */
  int            elitism;            /**< Nonzero keeps elite members. Default 1 (true). */
  size_t         elite_count;        /**< Elite members kept. Default 2. */
  double         tolerance;          /**< Stagnation threshold (20 generations). Default 1e-10. */
  uint64_t       seed;               /**< MT19937-64 seed. Default 42. */
} datamunge_optim_GAOptions;

/** @brief The documented defaults of datamunge_optim_GAOptions (text fields point at static
 * strings). */
DATAMUNGE_C_API datamunge_optim_GAOptions datamunge_optim_GAOptions_default(void);

/** @brief Minimizes @p function within [lower_bound, upper_bound].
 *
 *  The clamped start seeds one member; @p coordinates receive the best member of the final
 *  population (not the best ever evaluated).
 *  @param options Controls.  @param function Objective callbacks.
 *  @param coordinates Start (n values), overwritten with the best point.  @param n Dimension.
 *  @param lower_bound Lower bounds.  @param lower_size Their count (must be n).
 *  @param upper_bound Upper bounds.  @param upper_size Their count (must be n).
 *  @param value Receives its value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT
 *          ("GeneticAlgorithm::optimize: coordinates must not be empty", "...: bound size must
 *          match coordinates size", "...: lower_bound must be < upper_bound in every dimension",
 *          "...: population_size must be at least 2", "...: unknown selection_strategy '<s>'",
 *          "...: unknown crossover_strategy '<s>'");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates are then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_GeneticAlgorithm_optimize(
    const datamunge_optim_GAOptions*         options,
    const datamunge_optim_ArbitraryFunction* function,
    double*                                  coordinates,
    size_t                                   n,
    const double*                            lower_bound,
    size_t                                   lower_size,
    const double*                            upper_bound,
    size_t                                   upper_size,
    double*                                  value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_GENETIC_ALGORITHM_H */
