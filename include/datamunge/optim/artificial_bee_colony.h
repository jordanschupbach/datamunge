/** @file artificial_bee_colony.h
 *  @brief Artificial Bee Colony (Karaboga 2005): employed, onlooker and scout bee phases over food
 * sources.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): uniform01() for U(0, 1), -1 + 2 uniform01() for U(-1, 1), uniform_u64() for indices
 * and a cumulative-weight roulette (uniform01() * total) for the onlooker choice. C++:
 * datamunge/optim/artificial_bee_colony.hpp (ArtificialBeeColony) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_ARTIFICIAL_BEE_COLONY_H
#define DATAMUNGE_OPTIM_ARTIFICIAL_BEE_COLONY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of ArtificialBeeColony (C++ ArtificialBeeColonyOptions). */
typedef struct datamunge_optim_ArtificialBeeColonyOptions {
  size_t population_size; /**< Food sources (and employed/onlooker bees), at least 2. Default 40. */
  size_t abandonment_limit; /**< Failed trials before a scout replaces a source; 0 means
                               population_size * n. Default 0. */
  size_t   max_generations; /**< Maximum cycles. Default 500. */
  double   tolerance;       /**< Stagnation threshold (20 cycles). Default 1e-10. */
  uint64_t seed;            /**< MT19937-64 seed. Default 42. */
} datamunge_optim_ArtificialBeeColonyOptions;

/** @brief The documented defaults of datamunge_optim_ArtificialBeeColonyOptions. */
DATAMUNGE_C_API datamunge_optim_ArtificialBeeColonyOptions
datamunge_optim_ArtificialBeeColonyOptions_default(void);

/** @brief Minimizes @p function within [lower_bound, upper_bound].
 *
 *  The clamped start seeds one member; @p coordinates receive the best point found.
 *  @param options Controls.  @param function Objective callbacks.
 *  @param coordinates Start (n values), overwritten with the best point.  @param n Dimension.
 *  @param lower_bound Lower bounds.  @param lower_size Their count (must be n).
 *  @param upper_bound Upper bounds.  @param upper_size Their count (must be n).
 *  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT
 *          ("ArtificialBeeColony::optimize: coordinates must not be empty", "...: bound size must
 *          match coordinates size", "...: lower_bound must be < upper_bound in every dimension",
 *          "...: population_size must be at least 2");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates are then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_ArtificialBeeColony_optimize(
    const datamunge_optim_ArtificialBeeColonyOptions* options,
    const datamunge_optim_ArbitraryFunction*          function,
    double*                                           coordinates,
    size_t                                            n,
    const double*                                     lower_bound,
    size_t                                            lower_size,
    const double*                                     upper_bound,
    size_t                                            upper_size,
    double*                                           value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_ARTIFICIAL_BEE_COLONY_H */
