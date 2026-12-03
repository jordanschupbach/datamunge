/** @file ant_colony.h
 *  @brief Ant colony optimization for complete symmetric traveling-salesperson instances
 *         (Ant System, Ant Colony System, MAX-MIN, rank-based and elitist updates).
 *
 *  Draws come from an MT19937-64 engine seeded with options.seed: the start city uses
 *  datamunge_random_uniform_u64, the ACS greedy test datamunge_random_uniform01, and the
 *  proportional choice a cumulative-weight roulette over datamunge_random_uniform01. Batches are
 *  ranked with a stable sort (equal lengths keep construction order). Pheromone trails are kept in
 *  long double.
 *
 *  Distance matrices are passed as row pointers plus row lengths (validated: square, at least
 *  three cities, zero diagonal, symmetric, positive finite edges).
 *
 *  C++: datamunge/optim/ant_colony.hpp (AntColonyPolicy, AntColonyOptions, AntColonyResult,
 *  ant_colony_tour()) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_ANT_COLONY_H
#define DATAMUNGE_OPTIM_ANT_COLONY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Pheromone update policy (C++ AntColonyPolicy, same values). */
typedef enum datamunge_optim_AntColonyPolicy {
  DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ANT_SYSTEM = 0,        /**< Evaporate and reinforce all tours. */
  DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ANT_COLONY_SYSTEM = 1, /**< Greedy/proportional choice, local decay. */
  DATAMUNGE_OPTIM_ANT_COLONY_POLICY_MAX_MIN = 2,           /**< Iteration best, bounded trails, restarts. */
  DATAMUNGE_OPTIM_ANT_COLONY_POLICY_RANK_BASED = 3,        /**< Ranked top ants plus best overall. */
  DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ELITIST = 4            /**< All ants plus an elitist best deposit. */
} datamunge_optim_AntColonyPolicy;

/** @brief Budget, transition weights and pheromone settings (C++ AntColonyOptions). */
typedef struct datamunge_optim_AntColonyOptions {
  size_t evaluations;                     /**< Positive full-tour budget, counting repeats. */
  size_t ants;                            /**< Positive number of tours between global updates. */
  uint64_t seed;                          /**< Seed of the MT19937-64 engine. */
  datamunge_optim_AntColonyPolicy policy; /**< Transition and update policy. */
  double alpha;                           /**< Pheromone exponent, finite and nonnegative. */
  double beta;                            /**< Inverse-distance exponent, finite and nonnegative. */
  double evaporation;                     /**< Global evaporation fraction in (0, 1). */
  double exploitation;                    /**< ACS probability of greedy choice, in [0, 1]. */
  double local_decay;                     /**< ACS local decay toward the starting trail, in [0, 1]. */
  size_t rank_count;                      /**< Rank-based weights (positive). */
  double elite_weight;                    /**< Elitist extra weight, finite and nonnegative. */
  double min_trail_ratio;                 /**< MMAS floor as a fraction of the ceiling, in (0, 1]. */
  size_t restart_after;                   /**< MMAS stagnant iterations before a reset; 0 disables. */
} datamunge_optim_AntColonyOptions;

/** @brief Best tour and work summary (C++ AntColonyResult). */
typedef struct datamunge_optim_AntColonyResult {
  size_t* tour;       /**< Zero-based permutation of the cities (datamunge_alloc); closing edge implicit. */
  size_t size;        /**< Number of cities in @c tour. */
  double length;      /**< Length of the earliest shortest scored tour. */
  size_t evaluations; /**< Number of tours scored against the budget. */
  size_t restarts;    /**< MMAS trail resets performed. */
} datamunge_optim_AntColonyResult;

/** @brief The C++ defaults: 1000 evaluations, 20 ants, seed 42, Ant System, alpha 1, beta 2,
 *         evaporation 0.2, exploitation 0.9, local decay 0.1, rank count 6, elite weight 2,
 *         trail ratio 0.05, restart after 25. */
DATAMUNGE_C_API datamunge_optim_AntColonyOptions datamunge_optim_AntColonyOptions_default(void);

/** @brief Constructs and scores ant-colony tours on a complete symmetric graph (C++
 *         ant_colony_tour()).
 *  @param distances Row pointers of the cost matrix.  @param sizes Row lengths.
 *  @param n Number of rows (cities).
 *  @param options Search controls.
 *  @param out Receives the result (tour released with datamunge_optim_AntColonyResult_free()); zeroed
 *         on failure.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid ant colony size, budget or transition
 *          controls", "Invalid ACS probability or local decay", "Invalid MMAS trail ratio", "Rank
 *          count must be positive", "Invalid elitist deposit weight", "Unknown ant colony policy",
 *          or a tour-cost validation message); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_ant_colony_tour(const double* const* distances, const size_t* sizes,
                                                                 size_t n, const datamunge_optim_AntColonyOptions* options,
                                                                 datamunge_optim_AntColonyResult* out);

/** @brief Releases a result's tour (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_optim_AntColonyResult_free(datamunge_optim_AntColonyResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_ANT_COLONY_H */
