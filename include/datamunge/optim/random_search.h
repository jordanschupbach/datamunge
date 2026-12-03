/** @file random_search.h
 *  @brief Budgeted boxed random search over space-filling designs (uniform, Latin hypercube,
 *         shifted Sobol and Halton) and the Solis-Wets adaptive random walk.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): uniform01() for uniform points, Latin-hypercube jitter and Halton shifts,
 *  uniform_u64() for the Fisher-Yates strata permutations, raw next_u64() words for the Sobol
 *  digital shifts and normal() for Solis-Wets steps.
 *  C++: datamunge/optim/random_search.hpp (RandomSearch, SolisWets) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_RANDOM_SEARCH_H
#define DATAMUNGE_OPTIM_RANDOM_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Sampling design (C++ RandomDesign, same values). */
typedef enum datamunge_optim_RandomDesign {
  DATAMUNGE_OPTIM_DESIGN_UNIFORM         = 0, /**< Independent uniform draws. */
  DATAMUNGE_OPTIM_DESIGN_LATIN_HYPERCUBE = 1, /**< Independently permuted, uniformly jittered strata. */
  DATAMUNGE_OPTIM_DESIGN_SOBOL           = 2, /**< Digitally shifted Sobol sequence; at most 16 axes. */
  DATAMUNGE_OPTIM_DESIGN_HALTON          = 3  /**< Prime-base Halton sequence shifted modulo one. */
} datamunge_optim_RandomDesign;

/** @brief Random search controls (C++ RandomSearchOptions). */
typedef struct datamunge_optim_RandomSearchOptions {
  size_t                       evaluations; /**< Positive objective-call budget. Default 1000. */
  uint64_t                     seed;        /**< MT19937-64 seed. Default 42. */
  datamunge_optim_RandomDesign design;      /**< Sampling rule. Default uniform. */
} datamunge_optim_RandomSearchOptions;

/** @brief Solis-Wets controls (C++ SolisWetsOptions). */
typedef struct datamunge_optim_SolisWetsOptions {
  size_t   evaluations;  /**< Positive objective-call budget, including the start. Default 1000. */
  uint64_t seed;         /**< MT19937-64 seed. Default 42. */
  double   initial_step; /**< Gaussian deviation in box widths, in (0, 1]. Default 0.2. */
} datamunge_optim_SolisWetsOptions;

/** @brief The documented defaults of datamunge_optim_RandomSearchOptions. */
DATAMUNGE_C_API datamunge_optim_RandomSearchOptions datamunge_optim_RandomSearchOptions_default(void);

/** @brief The documented defaults of datamunge_optim_SolisWetsOptions. */
DATAMUNGE_C_API datamunge_optim_SolisWetsOptions datamunge_optim_SolisWetsOptions_default(void);

/** @brief Evaluates @p evaluations design points in the box and keeps the earliest best.
 *  @param coordinates n values (only the size matters), overwritten with the best point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the boxed-search errors, "unknown random
 *          design", "Sobol search supports up to 16 dimensions and 2^53 points");
 *          DATAMUNGE_DOMAIN_ERROR ("Boxed search requires finite objective values");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_RandomSearch_optimize(
    const datamunge_optim_RandomSearchOptions* options, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value);

/** @brief Solis-Wets search from the clamped start: biased Gaussian steps tried in both
 *         directions, with step doubling after 5 successes and halving after 3 failures.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the boxed-search errors, "SolisWets
 *          initial_step must be in (0, 1]"); DATAMUNGE_DOMAIN_ERROR ("Boxed search requires
 *          finite objective values"); DATAMUNGE_NO_MEMORY; or a callback's status
 *          (@p coordinates then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_SolisWets_optimize(
    const datamunge_optim_SolisWetsOptions* options, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_RANDOM_SEARCH_H */
