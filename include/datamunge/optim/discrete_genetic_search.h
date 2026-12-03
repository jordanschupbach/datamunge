/** @file discrete_genetic_search.h
 *  @brief Binary and permutation genetic search with generational, steady-state and island
 *         (ring migration) modes.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): uniform01() for U(0, 1) and Bernoulli(1/2) bits, uniform_u64() for indices and a
 *  Fisher-Yates shuffle (uniform_u64(0, i - 1) for i = n..2) for initial permutations.
 *  C++: datamunge/optim/discrete_genetic_search.hpp (discrete_genetic_search) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_DISCRETE_GENETIC_SEARCH_H
#define DATAMUNGE_OPTIM_DISCRETE_GENETIC_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Representation and operators (C++ GeneticEncoding). */
typedef enum datamunge_optim_GeneticEncoding {
  DATAMUNGE_OPTIM_GENETIC_ENCODING_BINARY = 0, /**< Bit mutation and uniform crossover. */
  DATAMUNGE_OPTIM_GENETIC_ENCODING_PERMUTATION =
      1 /**< Order crossover, swap or inversion mutation. */
} datamunge_optim_GeneticEncoding;

/** @brief Controls (C++ DiscreteGeneticOptions). */
typedef struct datamunge_optim_DiscreteGeneticOptions {
  size_t
      evaluations;   /**< Positive objective-call budget, including initialization. Default 1000. */
  uint64_t seed;     /**< MT19937-64 seed. Default 42. */
  int      encoding; /**< A datamunge_optim_GeneticEncoding value. Default binary. */
  size_t   population; /**< Members per island, at least 2. Default 24. */
  size_t   tournament; /**< Positive tournament size. Default 3. */
  double   crossover;  /**< Crossover probability in [0, 1]. Default 0.9. */
  double   mutation; /**< Per-bit (binary) or per-child (permutation) probability in [0, 1]. Default
                        0.1. */
  double
      inversion; /**< Inversion probability given a permutation mutation, in [0, 1]. Default 0.5. */
  int steady_state;          /**< Nonzero: replace the worst member after each child. Default 0. */
  size_t islands;            /**< Positive number of populations. Default 1. */
  size_t migration_interval; /**< Sweeps between ring migrations; 0 disables. Default 8. */
} datamunge_optim_DiscreteGeneticOptions;

/** @brief The documented defaults of datamunge_optim_DiscreteGeneticOptions. */
DATAMUNGE_C_API datamunge_optim_DiscreteGeneticOptions
datamunge_optim_DiscreteGeneticOptions_default(void);

/** @brief Loss of a complete point (@p size genes); writes it to @p value. */
typedef datamunge_status (*datamunge_optim_DiscreteGeneticObjective)(
    void*         user,
    const size_t* point,
    size_t        size,
    double*       value);

/** @brief Search result (C++ DiscreteDistributionResult). */
typedef struct datamunge_optim_DiscreteGeneticResult {
  size_t* point;       /**< Earliest point with the lowest value (library-allocated). */
  size_t  size;        /**< Its length (the dimensions). */
  double  value;       /**< Objective value at @p point. */
  size_t  evaluations; /**< Objective calls made. */
} datamunge_optim_DiscreteGeneticResult;

/** @brief Releases the point of @p result (NULL is ignored) and empties it. */
DATAMUNGE_C_API void datamunge_optim_DiscreteGeneticResult_free(
    datamunge_optim_DiscreteGeneticResult* result);

/** @brief Minimizes @p objective over bit vectors or permutations of 0..dimensions-1.
 *  @param objective Loss callback (NULL is invalid).  @param user Passed to it.
 *  @param dimensions Positive number of bits or permutation elements.
 *  @param options Controls.  @param result Receives the result; free with
 *         datamunge_optim_DiscreteGeneticResult_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid discrete genetic search domain or
 *          controls"); DATAMUNGE_DOMAIN_ERROR ("Discrete genetic loss must be finite");
 *          DATAMUNGE_NO_MEMORY; or the objective's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_discrete_genetic_search(
    datamunge_optim_DiscreteGeneticObjective      objective,
    void*                                         user,
    size_t                                        dimensions,
    const datamunge_optim_DiscreteGeneticOptions* options,
    datamunge_optim_DiscreteGeneticResult*        result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_DISCRETE_GENETIC_SEARCH_H */
