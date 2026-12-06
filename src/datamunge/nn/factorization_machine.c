/** @file factorization_machine.c
 *  @brief Native second-order factorization-machine formula. */

#include <datamunge/nn/factorization_machine.h>

#include "ops_impl.h"

datamunge_status datamunge_nn_factorized_interactions(const datamunge_nn_FormulaBackend* backend) {
  DATAMUNGE_TRY(datamunge_nn_formula_check_backend(backend));
  enum {
    x = DATAMUNGE_NN_FORMULA_INPUT,
    v,
    out = DATAMUNGE_NN_FORMULA_RESULT,
    tmp = DATAMUNGE_NN_FORMULA_TEMP,
    aux = DATAMUNGE_NN_FORMULA_AUX
  };
  datamunge_nn_FormulaLayout features, factors;
  DATAMUNGE_TRY(backend->layout(backend->user, x, &features));
  DATAMUNGE_TRY(backend->layout(backend->user, v, &factors));
  if (features.shape.rank != 2 || factors.shape.rank != 2 || !features.shape.dims ||
      !factors.shape.dims || features.shape.dims[1] <= 0 || factors.shape.dims[1] <= 0 ||
      features.shape.dims[1] != factors.shape.dims[0] || features.dtype != factors.dtype ||
      !datamunge_nn_dtype_is_floating(features.dtype))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "factorized_interactions: incompatible feature and factor matrices");

  const datamunge_nn_FormulaStep steps[] = {
      {DATAMUNGE_NN_FORMULA_MATMUL, out, x, v, 0},
      {DATAMUNGE_NN_FORMULA_SQUARE, out, out, out, 0},
      {DATAMUNGE_NN_FORMULA_SQUARE, tmp, x, x, 0},
      {DATAMUNGE_NN_FORMULA_SQUARE, aux, v, v, 0},
      {DATAMUNGE_NN_FORMULA_MATMUL, tmp, tmp, aux, 0},
      {DATAMUNGE_NN_FORMULA_SUBTRACT, out, out, tmp, 0},
      {DATAMUNGE_NN_FORMULA_SUM_LAST_KEEP, out, out, out, 0},
      {DATAMUNGE_NN_FORMULA_SCALE_LEFT, out, out, out, 0.5},
  };
  return datamunge_nn_formula_run(backend, steps, DATAMUNGE_NN_FORMULA_COUNT(steps));
}
