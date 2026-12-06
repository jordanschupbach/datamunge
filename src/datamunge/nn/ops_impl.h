/** @file ops_impl.h
 *  @brief Shared validation and slots for native tensor formulas. */
#ifndef DATAMUNGE_NN_OPS_IMPL_H
#define DATAMUNGE_NN_OPS_IMPL_H

#include <datamunge/nn/ops.h>

/** @brief Number of instructions in a native formula's local array. */
#define DATAMUNGE_NN_FORMULA_COUNT(steps) (sizeof(steps) / sizeof((steps)[0]))

/** @brief Check that operands share a logical shape and dtype. */
static inline bool datamunge_nn_formula_same_layout(
    datamunge_nn_FormulaLayout a,
    datamunge_nn_FormulaLayout b) {
  if (a.dtype != b.dtype || a.shape.rank != b.shape.rank)
    return false;
  if (a.shape.rank > 0 && (!a.shape.dims || !b.shape.dims))
    return false;
  for (size_t i = 0; i < a.shape.rank; ++i)
    if (a.shape.dims[i] != b.shape.dims[i])
      return false;
  return true;
}

/** @brief Require the callbacks needed by a formula with native input validation. */
static inline datamunge_status datamunge_nn_formula_check_backend(
    const datamunge_nn_FormulaBackend* backend) {
  if (!backend || !backend->layout || !backend->apply)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor formula: incomplete backend");
  return DATAMUNGE_OK;
}

#endif
