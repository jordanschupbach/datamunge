/** @file pareto_ant_colony.h
 *  @brief Pareto-ranked ant colony search for symmetric multiobjective tours.
 *
 *  Each ant draws a random positive blend of the objectives (datamunge_random_exponential(1) per
 *  weight from an MT19937-64 engine seeded with options.seed), then constructs a tour as Ant System
 *  does in datamunge/optim/ant_colony.h (same start, roulette and trail rules). Ranks and crowding
 *  come from datamunge_optim_nsga2_rank(); archive truncation keeps the most crowded points with a
 *  stable sort. Implemented in src/datamunge/optim/ant_colony.c.
 *
 *  Each cost matrix is passed as row pointers plus row lengths.
 *
 *  C++: datamunge/optim/pareto_ant_colony.hpp (ParetoAntOptions, ParetoTour, ParetoAntResult,
 *  pareto_ant_colony_tour()) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_PARETO_ANT_COLONY_H
#define DATAMUNGE_OPTIM_PARETO_ANT_COLONY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Total tour budget and Pareto-ranked pheromone controls (C++ ParetoAntOptions). */
typedef struct datamunge_optim_ParetoAntOptions {
  size_t evaluations; /**< Positive full-vector tour score budget. */
  uint64_t seed;      /**< Seed of the MT19937-64 engine. */
  size_t ants;        /**< Positive number of tours per pheromone update. */
  size_t capacity;    /**< Positive Pareto archive capacity. */
  double alpha;       /**< Nonnegative finite pheromone exponent. */
  double beta;        /**< Nonnegative finite inverse heuristic exponent. */
  double evaporation; /**< Evaporation fraction strictly between zero and one. */
} datamunge_optim_ParetoAntOptions;

/** @brief Nondominated tour archive (C++ ParetoAntResult). Point i has tour
 *         tours[i * cities, (i + 1) * cities) and objectives objectives[i * m, (i + 1) * m). */
typedef struct datamunge_optim_ParetoAntResult {
  size_t count;       /**< Number of archive points. */
  size_t cities;      /**< Cities per tour. */
  size_t m;           /**< Objectives per point (number of cost matrices). */
  size_t* tours;      /**< count x cities permutations, row-major (datamunge_alloc). */
  double* objectives; /**< count x m tour lengths in cost-matrix order (datamunge_alloc). */
  size_t evaluations; /**< Number of fully scored tours. */
} datamunge_optim_ParetoAntResult;

/** @brief The C++ defaults: 1000 evaluations, seed 42, 16 ants, capacity 32, alpha 1, beta 2,
 *         evaporation 0.2. */
DATAMUNGE_C_API datamunge_optim_ParetoAntOptions datamunge_optim_ParetoAntOptions_default(void);

/** @brief Constructs symmetric tours with Pareto-ranked colony reinforcement (C++
 *         pareto_ant_colony_tour()).
 *  @param costs Per matrix, its row pointers.  @param sizes Per matrix, its row lengths.
 *  @param rows Per matrix, its number of rows.  @param m Number of matrices.
 *  @param options Search controls.
 *  @param out Receives the archive (release with datamunge_optim_ParetoAntResult_free()); zeroed on
 *         failure.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid Pareto ant controls or objective
 *          count", "Pareto tour objective shapes must match", or a tour-cost validation message);
 *          DATAMUNGE_DOMAIN_ERROR ("Nonfinite Pareto tour length"); DATAMUNGE_LENGTH_ERROR (the
 *          NSGA-II ranker's cohort cap); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_pareto_ant_colony_tour(const double* const* const* costs,
                                                                        const size_t* const* sizes, const size_t* rows,
                                                                        size_t m,
                                                                        const datamunge_optim_ParetoAntOptions* options,
                                                                        datamunge_optim_ParetoAntResult* out);

/** @brief Releases an archive's arrays (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_optim_ParetoAntResult_free(datamunge_optim_ParetoAntResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_PARETO_ANT_COLONY_H */
