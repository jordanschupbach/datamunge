/** @file stochastic_approximation.h
 *  @brief Boxed stochastic approximation (SPSA / RDSA): paired objective probes estimate a
 *         gradient in the unit box, followed by a clamped descent step with decaying gains.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): bernoulli(1/2) for SPSA signs and normal() for RDSA directions.
 *  C++: datamunge/optim/stochastic_approximation.hpp (StochasticApproximation) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_STOCHASTIC_APPROXIMATION_H
#define DATAMUNGE_OPTIM_STOCHASTIC_APPROXIMATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Gradient estimator (C++ StochasticApproximationMethod, same values). */
typedef enum datamunge_optim_StochasticApproximationMethod {
  DATAMUNGE_OPTIM_SA_SPSA = 0, /**< Independent signed simultaneous perturbations. */
  DATAMUNGE_OPTIM_SA_RDSA = 1  /**< Gaussian (spherical) directions, random-direction derivative. */
} datamunge_optim_StochasticApproximationMethod;

/** @brief Gain schedule and budget (C++ StochasticApproximationOptions). */
typedef struct datamunge_optim_StochasticApproximationOptions {
  size_t   evaluations;  /**< Positive objective-call budget including the initial trial. Default 1000. */
  uint64_t seed;         /**< MT19937-64 seed. Default 42. */
  datamunge_optim_StochasticApproximationMethod method; /**< Estimator. Default SPSA. */
  double gain;               /**< Positive finite descent numerator. Default 0.1. */
  double perturbation;       /**< Initial unit-box probe radius in (0, 1]. Default 0.1. */
  double stability;          /**< Finite nonnegative gain-schedule shift. Default 10. */
  double gain_decay;         /**< Finite nonnegative gain exponent. Default 0.602. */
  double perturbation_decay; /**< Finite nonnegative radius exponent. Default 0.101. */
} datamunge_optim_StochasticApproximationOptions;

/** @brief The documented defaults of datamunge_optim_StochasticApproximationOptions. */
DATAMUNGE_C_API datamunge_optim_StochasticApproximationOptions datamunge_optim_StochasticApproximationOptions_default(
    void);

/** @brief Minimizes @p function over the box [lower, upper] within the evaluation budget.
 *  @param options Controls.  @param function Objective.
 *  @param coordinates Start (n values; clamped into the box), overwritten with the earliest best
 *         point evaluated.  @param n Dimension.
 *  @param lower Lower bounds.  @param lower_size Their count.  @param upper Upper bounds.
 *  @param upper_size Their count.  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Boxed search requires a nonempty box and
 *          positive budget", "Boxed search requires finite ordered bounds", "Invalid stochastic
 *          approximation controls", "Boxed search requires a finite start");
 *          DATAMUNGE_DOMAIN_ERROR ("Boxed search requires finite objective values");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_StochasticApproximation_optimize(
    const datamunge_optim_StochasticApproximationOptions* options, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_STOCHASTIC_APPROXIMATION_H */
