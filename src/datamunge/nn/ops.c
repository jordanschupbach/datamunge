/** @file ops.c
 *  @brief Evaluate tensor primitive sequences. */

#include <datamunge/nn/ops.h>

datamunge_status datamunge_nn_formula_run(
    const datamunge_nn_FormulaBackend* backend,
    const datamunge_nn_FormulaStep*    steps,
    size_t                             count) {
  if (count == 0)
    return DATAMUNGE_OK;
  if (!backend || !backend->apply || !steps)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "tensor formula: missing backend or instructions");
  for (size_t i = 0; i < count; ++i)
    DATAMUNGE_TRY(backend->apply(backend->user, &steps[i]));
  return DATAMUNGE_OK;
}
