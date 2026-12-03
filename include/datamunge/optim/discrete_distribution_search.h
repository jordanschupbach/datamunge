/** @file discrete_distribution_search.h
 *  @brief Estimation-of-distribution search over categorical and binary points: cross-entropy,
 *         UMDA, PBIL, compact GA, MIMIC chains and BOA networks.
 *
 *  Coordinate j takes labels 0..cardinalities[j]-1. Cross-entropy accepts any positive
 *  cardinalities; the other methods require binary coordinates. Draws come from a local
 *  MT19937-64 stream seeded with options.seed: uniforms are datamunge_random_uniform01(),
 *  bounded integers datamunge_random_uniform_u64(), and a categorical draw takes one uniform u
 *  and returns the first category whose cumulative weight exceeds u times the total weight.
 *
 *  C++: datamunge/optim/discrete_distribution_search.hpp wraps this API.
 *
 *  References: Rubinstein (1999), doi:10.1023/A:1010091220143; Baluja (1994), CMU-CS-94-163;
 *  Harik, Lobo and Goldberg (1999), doi:10.1109/4235.797971; De Bonet, Isbell and Viola (1997),
 *  MIMIC; Pelikan, Goldberg and Cantu-Paz (1999), BOA.
 */
#ifndef DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_SEARCH_H
#define DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Probability model and update rule. */
typedef enum datamunge_optim_DiscreteDistributionMethod {
  DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_CROSS_ENTROPY = 0, /**< Smoothed per-axis categorical frequencies. */
  DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_UMDA = 1,          /**< Refit binary marginals by elite frequencies. */
  DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_PBIL = 2,          /**< Move toward the batch best, then mutate. */
  DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_COMPACT_GA = 3,    /**< Pairwise winner-loser updates. */
  DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_MIMIC = 4,         /**< Binary dependency chain by conditional entropy. */
  DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_BOA = 5            /**< Greedy BIC Bayesian network. */
} datamunge_optim_DiscreteDistributionMethod;

/** @brief Budget, model and update parameters (see the C++ DiscreteDistributionOptions). */
typedef struct datamunge_optim_DiscreteDistributionOptions {
  size_t evaluations;          /**< Positive objective-call budget; default 1000. */
  uint64_t seed;               /**< MT19937-64 seed; default 42. */
  int method;                  /**< A datamunge_optim_DiscreteDistributionMethod; default cross-entropy. */
  size_t population;           /**< Positive batch size (compact GA uses pairs); default 32. */
  double elite_fraction;       /**< Selected fraction for CEM, UMDA, MIMIC and BOA, in (0, 1]; default 0.25. */
  double learning_rate;        /**< CEM/PBIL blend, in (0, 1]; default 0.3. */
  double mutation_probability; /**< PBIL per-coordinate mutation chance, in [0, 1]; default 0.02. */
  double mutation_strength;    /**< PBIL blend toward the random bit, in [0, 1]; default 0.05. */
  size_t virtual_population;   /**< Compact GA inverse step, at least 2; default 32. */
  size_t maximum_parents;      /**< BOA parent limit in [1, 3]; default 2. */
  double exploration;          /**< Uniform mixture per sampled coordinate, in [0, 1]; default 0.02. */
} datamunge_optim_DiscreteDistributionOptions;

/** @brief The default options.
 *  @return The defaults. */
DATAMUNGE_C_API datamunge_optim_DiscreteDistributionOptions datamunge_optim_DiscreteDistributionOptions_default(void);

/** @brief Loss of a complete categorical point.
 *  @param user Caller data.
 *  @param point The category of each coordinate.
 *  @param dimension Number of coordinates.
 *  @param loss Receives the loss.
 *  @return DATAMUNGE_OK, or a failure that stops the search and is returned. */
typedef datamunge_status (*datamunge_optim_CategoricalObjective)(void* user, const size_t* point, size_t dimension,
                                                                  double* loss);

/** @brief Library-owned incumbent and call count. Release with
 *         datamunge_optim_DiscreteDistributionResult_free(). */
typedef struct datamunge_optim_DiscreteDistributionResult {
  size_t* point;      /**< Earliest point with the lowest observed loss. */
  size_t dimension;   /**< Number of coordinates. */
  double value;       /**< Loss at point. */
  size_t evaluations; /**< Objective calls, including duplicates. */
} datamunge_optim_DiscreteDistributionResult;

/** @brief Releases a result's point and zeroes it (NULL is accepted).
 *  @param r The result. */
DATAMUNGE_C_API void datamunge_optim_DiscreteDistributionResult_free(datamunge_optim_DiscreteDistributionResult* r);

/** @brief Samples category assignments and adapts the probability model under a fixed budget.
 *  @param objective Loss callback (NULL is invalid).
 *  @param user Passed to objective.
 *  @param cardinalities Category count of each coordinate.
 *  @param dimension Number of coordinates (positive).
 *  @param options Controls.
 *  @param out Receives the best point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid discrete distribution search
 *          domain or budget", "Invalid discrete distribution update controls");
 *          DATAMUNGE_DOMAIN_ERROR ("Discrete distribution search requires finite loss");
 *          DATAMUNGE_NO_MEMORY; or the objective's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_discrete_distribution_search(
    datamunge_optim_CategoricalObjective objective, void* user, const size_t* cardinalities, size_t dimension,
    const datamunge_optim_DiscreteDistributionOptions* options, datamunge_optim_DiscreteDistributionResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_SEARCH_H */
