/** @file federated_average.c
 *  @brief Native sample-count-weighted tensor aggregation. */

#include <datamunge/nn/federated_average.h>

#include "ops_impl.h"

datamunge_status datamunge_nn_federated_average(
    const datamunge_nn_FormulaBackend* backend,
    const int64_t*                     counts,
    size_t                             count_length,
    size_t                             clients) {
  if (!counts || clients == 0 || clients != count_length ||
      clients > SIZE_MAX - DATAMUNGE_NN_FORMULA_INPUT)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid federated averaging inputs");
  DATAMUNGE_TRY(datamunge_nn_formula_check_backend(backend));
  enum {
    first = DATAMUNGE_NN_FORMULA_INPUT,
    out   = DATAMUNGE_NN_FORMULA_RESULT,
    tmp   = DATAMUNGE_NN_FORMULA_TEMP
  };
  datamunge_nn_FormulaLayout first_layout;
  DATAMUNGE_TRY(backend->layout(backend->user, first, &first_layout));
  if (first_layout.dtype < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid federated averaging inputs");
  if (!datamunge_nn_dtype_is_floating(first_layout.dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Client parameters must be floating-point");

  long double total = 0;
  for (size_t i = 0; i < clients; ++i) {
    datamunge_nn_FormulaLayout client = first_layout;
    if (i != 0 && counts[i] >= 0)
      DATAMUNGE_TRY(backend->layout(backend->user, first + i, &client));
    if (counts[i] < 0 || !datamunge_nn_formula_same_layout(first_layout, client))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "Invalid client shape, dtype or sample count");
    total += counts[i];
  }
  if (total == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Federated sample count must be positive");

  const datamunge_nn_FormulaStep initial = {DATAMUNGE_NN_FORMULA_ZEROS_LIKE, out, first, first, 0};
  DATAMUNGE_TRY(datamunge_nn_formula_run(backend, &initial, 1));
  for (size_t i = 0; i < clients; ++i) {
    if (counts[i] > 0) {
      const size_t                   slot    = first + i;
      const datamunge_nn_FormulaStep steps[] = {
          {DATAMUNGE_NN_FORMULA_SCALE_RIGHT, tmp, slot, slot, (double)(counts[i] / total)},
          {DATAMUNGE_NN_FORMULA_ADD, out, out, tmp, 0},
      };
      DATAMUNGE_TRY(datamunge_nn_formula_run(backend, steps, DATAMUNGE_NN_FORMULA_COUNT(steps)));
    }
  }
  return DATAMUNGE_OK;
}
