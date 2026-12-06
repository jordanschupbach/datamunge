/** @file autodiff.c
 *  @brief Forward, second-order and reverse differentiation drivers. */
#include <datamunge/autodiff/autodiff.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>

/** @brief Check array dimensions before allocating or indexing a result. */
static datamunge_status check_size(size_t count, size_t item_size) {
  if (count > (size_t)PTRDIFF_MAX / item_size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "autodiff: array exceeds storage capacity");
  return DATAMUNGE_OK;
}

/** @brief Check a flat row-major matrix before forming its element count. */
static datamunge_status matrix_size(size_t rows, size_t cols) {
  if (cols && rows > (size_t)PTRDIFF_MAX / sizeof(double) / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "autodiff: matrix exceeds storage capacity");
  return DATAMUNGE_OK;
}

/** @brief Reinitialize all primal values and seed derivatives for a forward evaluation. */
static void
seed_duals(datamunge_autodiff_Dual* seeded, const double* x, size_t count, size_t column) {
  for (size_t i = 0; i < count; ++i)
    seeded[i] = datamunge_autodiff_seed_dual(x[i], i, column);
}

datamunge_status datamunge_autodiff_derivative(
    datamunge_autodiff_DualScalarFn fn,
    void*                           userdata,
    double                          x,
    double*                         out) {
  datamunge_autodiff_Dual result = {0};
  DATAMUNGE_TRY(fn(userdata, (datamunge_autodiff_Dual){x, 1.0}, &result));
  *out = result.derivative;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_autodiff_gradient_forward(
    datamunge_autodiff_DualGradientFn fn,
    void*                             userdata,
    const double*                     x,
    size_t                            count,
    double*                           out) {
  if (!count)
    return DATAMUNGE_OK;
  DATAMUNGE_TRY(check_size(count, sizeof(datamunge_autodiff_Dual)));
  datamunge_autodiff_Dual* seeded = datamunge_alloc(count * sizeof *seeded);
  if (!seeded)
    return DATAMUNGE_NO_MEMORY;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < count; ++i) {
    seed_duals(seeded, x, count, i);
    datamunge_autodiff_Dual result = {0};
    status                         = fn(userdata, seeded, count, &result);
    if (status != DATAMUNGE_OK)
      break;
    out[i] = result.derivative;
  }
  datamunge_free(seeded);
  return status;
}

/** @brief Build the full Jacobian after learning its row count from the first evaluation. */
static datamunge_status jacobian(
    datamunge_autodiff_JacobianFn fn,
    void*                         userdata,
    const double*                 x,
    size_t                        count,
    datamunge_autodiff_Dual*      seeded,
    double**                      data,
    size_t*                       rows) {
  size_t cursor = 0, col = 0;
  while (datamunge_autodiff_next_forward(count, &cursor, &col)) {
    seed_duals(seeded, x, count, col);
    const double* derivatives  = NULL;
    size_t        output_count = 0;
    DATAMUNGE_TRY(fn(userdata, seeded, count, &derivatives, &output_count));
    if (!col) {
      DATAMUNGE_TRY(matrix_size(output_count, count));
      *rows = output_count;
      if (*rows) {
        *data = datamunge_calloc(*rows * count, sizeof **data);
        if (!*data)
          return DATAMUNGE_NO_MEMORY;
      }
    }
    if (output_count > *rows)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "autodiff: Jacobian output count increased");
    for (size_t row = 0; row < output_count; ++row)
      (*data)[row * count + col] = derivatives[row];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_autodiff_jacobian_forward(
    datamunge_autodiff_JacobianFn fn,
    void*                         userdata,
    const double*                 x,
    size_t                        count,
    double**                      out,
    size_t*                       rows) {
  DATAMUNGE_TRY(check_size(count, sizeof(datamunge_autodiff_Dual)));
  datamunge_autodiff_Dual* seeded = count ? datamunge_alloc(count * sizeof *seeded) : NULL;
  if (count && !seeded)
    return DATAMUNGE_NO_MEMORY;
  double*                data   = NULL;
  size_t                 height = 0;
  const datamunge_status status = jacobian(fn, userdata, x, count, seeded, &data, &height);
  datamunge_free(seeded);
  if (status != DATAMUNGE_OK) {
    datamunge_free(data);
    return status;
  }
  *out  = data;
  *rows = height;
  return DATAMUNGE_OK;
}

/** @brief Evaluate the upper triangle in row order and mirror each entry immediately. */
static datamunge_status hessian(
    datamunge_autodiff_HessianFn  fn,
    void*                         userdata,
    const double*                 x,
    size_t                        count,
    datamunge_autodiff_HyperDual* seeded,
    double*                       out) {
  for (size_t i = 0; i < count; ++i) {
    for (size_t j = i; j < count; ++j) {
      for (size_t k = 0; k < count; ++k)
        seeded[k] = datamunge_autodiff_seed_hyperdual(x[k], k, i, j);
      datamunge_autodiff_HyperDual result = {0};
      DATAMUNGE_TRY(fn(userdata, seeded, count, &result));
      out[i * count + j] = out[j * count + i] = result.eps1eps2;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_autodiff_hessian(
    datamunge_autodiff_HessianFn fn,
    void*                        userdata,
    const double*                x,
    size_t                       count,
    double*                      out) {
  if (!count)
    return DATAMUNGE_OK;
  DATAMUNGE_TRY(matrix_size(count, count));
  DATAMUNGE_TRY(check_size(count, sizeof(datamunge_autodiff_HyperDual)));
  datamunge_autodiff_HyperDual* seeded = datamunge_alloc(count * sizeof *seeded);
  if (!seeded)
    return DATAMUNGE_NO_MEMORY;
  const datamunge_status status = hessian(fn, userdata, x, count, seeded, out);
  datamunge_free(seeded);
  return status;
}

datamunge_status datamunge_autodiff_reverse_seed(
    datamunge_autodiff_Tape* tape,
    const double*            x,
    size_t                   count,
    datamunge_autodiff_Var*  inputs) {
  for (size_t i = 0; i < count; ++i)
    DATAMUNGE_TRY(datamunge_autodiff_Var_leaf(tape, x[i], &inputs[i]));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_autodiff_reverse_adjoint(
    const datamunge_autodiff_Tape* tape,
    size_t                         output,
    const datamunge_autodiff_Var*  inputs,
    size_t                         count,
    double*                        out) {
  const size_t size = datamunge_autodiff_Tape_size(tape);
  if (output >= size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tape::backward: output index out of range");
  for (size_t i = 0; i < count; ++i)
    if (inputs[i].index >= size)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "autodiff: input index out of range");
  double* adjoints = datamunge_alloc(size * sizeof *adjoints);
  if (!adjoints)
    return DATAMUNGE_NO_MEMORY;
  const datamunge_status status = datamunge_autodiff_Tape_backward(tape, output, adjoints, size);
  if (status == DATAMUNGE_OK)
    for (size_t i = 0; i < count; ++i)
      out[i] = adjoints[inputs[i].index];
  datamunge_free(adjoints);
  return status;
}

/** @brief Seed, evaluate and sweep on the same live native tape. */
static datamunge_status reverse(
    datamunge_autodiff_ReverseFn fn,
    void*                        userdata,
    const double*                x,
    size_t                       count,
    datamunge_autodiff_Tape*     tape,
    datamunge_autodiff_Var*      inputs,
    double*                      value,
    double*                      out) {
  DATAMUNGE_TRY(datamunge_autodiff_reverse_seed(tape, x, count, inputs));
  datamunge_autodiff_Var result = {0};
  DATAMUNGE_TRY(fn(userdata, tape, inputs, count, &result));
  if (result.tape != tape)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "autodiff: output belongs to a different Tape");
  DATAMUNGE_TRY(datamunge_autodiff_reverse_adjoint(tape, result.index, inputs, count, out));
  *value = result.value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_autodiff_gradient_reverse(
    datamunge_autodiff_ReverseFn fn,
    void*                        userdata,
    const double*                x,
    size_t                       count,
    double*                      value,
    double*                      out) {
  DATAMUNGE_TRY(check_size(count, sizeof(datamunge_autodiff_Var)));
  datamunge_autodiff_Tape* tape = NULL;
  DATAMUNGE_TRY(datamunge_autodiff_Tape_create(&tape));
  datamunge_autodiff_Var* inputs = count ? datamunge_alloc(count * sizeof *inputs) : NULL;
  datamunge_status        status = DATAMUNGE_NO_MEMORY;
  if (!count || inputs)
    status = reverse(fn, userdata, x, count, tape, inputs, value, out);
  datamunge_free(inputs);
  datamunge_autodiff_Tape_free(tape);
  return status;
}
