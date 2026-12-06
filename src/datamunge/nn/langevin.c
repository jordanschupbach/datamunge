/** @file langevin.c
 *  @brief Native stochastic-gradient Langevin step. */

#include <datamunge/nn/langevin.h>
#include <math.h>

#include "ops_impl.h"

datamunge_status datamunge_nn_stochastic_gradient_langevin_step(
    const datamunge_nn_FormulaBackend* backend,
    double                             step) {
  DATAMUNGE_TRY(datamunge_nn_formula_check_backend(backend));
  enum {
    x = DATAMUNGE_NN_FORMULA_INPUT,
    gradient,
    noise,
    out = DATAMUNGE_NN_FORMULA_RESULT,
    tmp = DATAMUNGE_NN_FORMULA_TEMP
  };
  datamunge_nn_FormulaLayout position, drift, innovation;
  DATAMUNGE_TRY(backend->layout(backend->user, x, &position));
  DATAMUNGE_TRY(backend->layout(backend->user, gradient, &drift));
  DATAMUNGE_TRY(backend->layout(backend->user, noise, &innovation));
  if (!datamunge_nn_dtype_is_floating(position.dtype) ||
      !datamunge_nn_formula_same_layout(position, drift) ||
      !datamunge_nn_formula_same_layout(position, innovation) || !isfinite(step) || step <= 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "invalid Langevin position, gradient, innovation or step");

  const datamunge_nn_FormulaStep steps[] = {
      {DATAMUNGE_NN_FORMULA_SCALE_LEFT, tmp, gradient, gradient, 0.5 * step},
      {DATAMUNGE_NN_FORMULA_SUBTRACT, out, x, tmp, 0},
      {DATAMUNGE_NN_FORMULA_SCALE_LEFT, tmp, noise, noise, sqrt(step)},
      {DATAMUNGE_NN_FORMULA_ADD, out, out, tmp, 0},
  };
  return datamunge_nn_formula_run(backend, steps, DATAMUNGE_NN_FORMULA_COUNT(steps));
}
