/** @file linear_prototypes.c
 *  @brief Native projected ascent for linear score prototypes. */

#include <datamunge/nn/linear_prototypes.h>
#include <math.h>

#include "ops_impl.h"

datamunge_status datamunge_nn_fit_linear_prototypes(
    const datamunge_nn_FormulaBackend* backend,
    double                             penalty,
    int                                steps,
    double                             rate) {
  DATAMUNGE_TRY(datamunge_nn_formula_check_backend(backend));
  enum {
    x   = DATAMUNGE_NN_FORMULA_INPUT,
    out = DATAMUNGE_NN_FORMULA_RESULT,
    tmp = DATAMUNGE_NN_FORMULA_TEMP
  };
  datamunge_nn_FormulaLayout directions;
  DATAMUNGE_TRY(backend->layout(backend->user, x, &directions));
  if (directions.shape.rank != 2 || !directions.shape.dims || directions.shape.dims[0] <= 0 ||
      directions.shape.dims[1] <= 0 || !datamunge_nn_dtype_is_floating(directions.dtype) ||
      !isfinite(penalty) || penalty <= 0 || steps < 0 || !isfinite(rate) || rate <= 0 ||
      rate * penalty >= 2)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "fit_linear_prototypes: invalid directions or optimizer settings");

  const datamunge_nn_FormulaStep initial = {DATAMUNGE_NN_FORMULA_FULL_LIKE, out, x, x, 0.5};
  DATAMUNGE_TRY(datamunge_nn_formula_run(backend, &initial, 1));
  const datamunge_nn_FormulaStep ascent[] = {
      {DATAMUNGE_NN_FORMULA_SUB_SCALAR, tmp, out, out, 0.5},
      {DATAMUNGE_NN_FORMULA_SCALE_LEFT, tmp, tmp, tmp, penalty},
      {DATAMUNGE_NN_FORMULA_SUBTRACT, tmp, x, tmp, 0},
      {DATAMUNGE_NN_FORMULA_SCALE_LEFT, tmp, tmp, tmp, rate},
      {DATAMUNGE_NN_FORMULA_ADD, out, out, tmp, 0},
      {DATAMUNGE_NN_FORMULA_CLIP_UNIT, out, out, out, 0},
  };
  for (int i = 0; i < steps; ++i)
    DATAMUNGE_TRY(datamunge_nn_formula_run(backend, ascent, DATAMUNGE_NN_FORMULA_COUNT(ascent)));
  return DATAMUNGE_OK;
}
