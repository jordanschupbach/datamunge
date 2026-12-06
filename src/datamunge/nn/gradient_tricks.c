/** @file gradient_tricks.c
 *  @brief Public C entry points for straight-through estimators and custom gradients. */
#include "gradient_tricks_impl.h"

datamunge_status datamunge_nn_gradient_plan(
    datamunge_nn_GradientTrick   kind,
    datamunge_nn_GradientOptions options,
    datamunge_nn_GradientPlan*   out) {
  return datamunge_nn_gradient_plan_inline(kind, options, out);
}

datamunge_status datamunge_nn_gradient_run(
    const datamunge_nn_GradientPlan*    plan,
    bool                                gradient,
    const datamunge_nn_GradientBackend* backend,
    size_t*                             out) {
  return datamunge_nn_gradient_run_inline(plan, gradient, backend, out);
}
