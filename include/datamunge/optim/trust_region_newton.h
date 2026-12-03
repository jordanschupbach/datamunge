/** @file trust_region_newton.h
 *  @brief Cauchy-point trust-region Newton iteration on the HessianFunction callback table.
 *
 *  Each iteration clips the steepest-descent ray with g'Hg and the current radius, accepts any
 *  strict objective decrease (doubling the radius up to max_radius) and otherwise halves the
 *  radius; it stops on a small gradient norm or radius.
 *  C++: datamunge/optim/trust_region_newton.hpp (TrustRegionNewton) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_TRUST_REGION_NEWTON_H
#define DATAMUNGE_OPTIM_TRUST_REGION_NEWTON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of TrustRegionNewton (C++ TrustRegionNewtonOptions). */
typedef struct datamunge_optim_TrustRegionNewtonOptions {
  double initial_radius; /**< Positive starting radius. Default 1.0. */
  double max_radius;     /**< Maximum radius after successful steps. Default 1000.0. */
  size_t max_iterations; /**< Maximum iterations; zero performs no updates. Default 200. */
  double tolerance;      /**< Gradient-norm and radius stopping threshold. Default 1e-8. */
} datamunge_optim_TrustRegionNewtonOptions;

/** @brief The documented defaults of datamunge_optim_TrustRegionNewtonOptions. */
DATAMUNGE_C_API datamunge_optim_TrustRegionNewtonOptions datamunge_optim_TrustRegionNewtonOptions_default(void);

/** @brief Minimizes @p function from @p coordinates, updated in place.
 *  @param options Controls.  @param function Objective, gradient and Hessian callbacks.
 *  @param coordinates Start (n values), overwritten with each accepted point.  @param n Dimension.
 *  @param value Receives the objective at the returned coordinates.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TrustRegionNewton: initial_radius must be
 *          positive", "TrustRegionNewton: gradient returned <k> values for <n> coordinates",
 *          "TrustRegionNewton: hessian returned <r> x <c> for <n> coordinates");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates keep the last accepted point). */
DATAMUNGE_C_API datamunge_status datamunge_optim_TrustRegionNewton_optimize(
    const datamunge_optim_TrustRegionNewtonOptions* options, const datamunge_optim_HessianFunction* function,
    double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_TRUST_REGION_NEWTON_H */
