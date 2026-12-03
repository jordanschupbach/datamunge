/** @file natural_evolution_search.h
 *  @brief Objective-only natural evolution strategies (xNES, SNES) and antithetic random search
 *         (OpenAI-ES with Adam, ARS) in the unit box.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library sampler
 *  normal() (random.h). Rank utilities use a stable merge sort.
 *  C++: datamunge/optim/natural_evolution_search.hpp (NaturalEvolutionSearch) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_NATURAL_EVOLUTION_SEARCH_H
#define DATAMUNGE_OPTIM_NATURAL_EVOLUTION_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Update rule (C++ NaturalSearchMethod, same values). */
typedef enum datamunge_optim_NaturalSearchMethod {
  DATAMUNGE_OPTIM_NES_XNES      = 0, /**< Full covariance exponential NES. */
  DATAMUNGE_OPTIM_NES_SNES      = 1, /**< Separable diagonal NES. */
  DATAMUNGE_OPTIM_NES_OPENAI_ES = 2, /**< Antithetic directions, centered ranks and Adam. */
  DATAMUNGE_OPTIM_NES_ARS       = 3  /**< Augmented random search. */
} datamunge_optim_NaturalSearchMethod;

/** @brief Budget and update settings (C++ NaturalSearchOptions). */
typedef struct datamunge_optim_NaturalSearchOptions {
  size_t   evaluations; /**< Positive cap, including the start and final center. Default 1000. */
  uint64_t seed;        /**< MT19937-64 seed. Default 42. */
  datamunge_optim_NaturalSearchMethod method; /**< Update rule. Default SNES. */
  size_t population;          /**< Draws per NES batch or direction pairs per antithetic batch. Default 24. */
  double scale;               /**< Initial deviation in box widths, in (0, 1]. Default 0.15. */
  double learning_rate;       /**< Center learning rate in (0, 1]. Default 0.1. */
  double covariance_rate;     /**< NES log-scale / covariance rate in (0, 1]. Default 0.2. */
  size_t retained_directions; /**< ARS retained directions; zero uses all. Default 0. */
} datamunge_optim_NaturalSearchOptions;

/** @brief The documented defaults of datamunge_optim_NaturalSearchOptions. */
DATAMUNGE_C_API datamunge_optim_NaturalSearchOptions datamunge_optim_NaturalSearchOptions_default(void);

/** @brief Minimizes @p function over the box [lower, upper] within the evaluation budget.
 *  @param options Controls.  @param function Objective.
 *  @param coordinates Start (n values; clamped and evaluated first), overwritten with the
 *         earliest best point evaluated.  @param n Dimension.
 *  @param lower Lower bounds.  @param lower_size Their count.  @param upper Upper bounds.
 *  @param upper_size Their count.  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the boxed-search errors, "Invalid natural or
 *          antithetic evolution search controls"); DATAMUNGE_LENGTH_ERROR ("Natural evolution
 *          factor dimensions overflow"); DATAMUNGE_DOMAIN_ERROR ("Boxed search requires finite
 *          objective values"); DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates then
 *          unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_NaturalEvolutionSearch_optimize(
    const datamunge_optim_NaturalSearchOptions* options, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_NATURAL_EVOLUTION_SEARCH_H */
