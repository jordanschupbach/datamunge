/** @file rbf.c
 *  @brief Validate and schedule Gaussian radial-basis features. */
#include <datamunge/compute/context.h>
#include <datamunge/nn/dtype.h>
#include <datamunge/nn/rbf.h>
#include <datamunge/nn/shape.h>
#include <math.h>

/** @brief Validate the paired inputs and the size of the broadcast intermediate. */
static datamunge_status validate(
    datamunge_nn_RbfInput input,
    datamunge_nn_RbfInput centers,
    double                width,
    size_t                max_elements) {
  if (input.rank != 2 || centers.rank != 2 || !input.shape || !centers.shape ||
      input.shape[1] <= 0 || input.shape[1] != centers.shape[1] || input.dtype != centers.dtype ||
      (input.dtype != DATAMUNGE_NN_FLOAT32 && input.dtype != DATAMUNGE_NN_FLOAT64) ||
      input.backend != DATAMUNGE_COMPUTE_CPU || centers.backend != DATAMUNGE_COMPUTE_CPU ||
      !isfinite(width) || width <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rbf_features: shape/dtype/device/width");
  if (input.dtype == DATAMUNGE_NN_FLOAT32) {
    const float rounded = (float)width;
    if (!isfinite(rounded) || rounded <= 0)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "rbf_features: width not representable in Float32");
  }
  const int64_t shape[3] = {input.shape[0], centers.shape[0], input.shape[1]};
  int64_t       elements;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(shape, 3, &elements));
  if (max_elements && (uint64_t)elements > max_elements)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rbf_features: intermediate element policy");
  return DATAMUNGE_OK;
}

/** @brief Check the tensor represented by a workspace slot for nonfinite data. */
static datamunge_status require_finite(
    const datamunge_nn_RbfBackend* backend,
    size_t                         slot,
    datamunge_status               failure,
    const char*                    message) {
  bool finite;
  DATAMUNGE_TRY(backend->finite(backend->user, slot, &finite));
  return finite ? DATAMUNGE_OK : datamunge_error(failure, "%s", message);
}

datamunge_status datamunge_nn_rbf_features(
    datamunge_nn_RbfInput          input,
    datamunge_nn_RbfInput          centers,
    double                         width,
    size_t                         max_elements,
    const datamunge_nn_RbfBackend* backend,
    size_t*                        out) {
  if (!backend || !backend->finite || !backend->apply || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rbf_features: missing backend or output");
  DATAMUNGE_TRY(validate(input, centers, width, max_elements));
  DATAMUNGE_TRY(require_finite(
      backend, 0, DATAMUNGE_INVALID_ARGUMENT, "rbf_features: nonfinite input/centers"));
  DATAMUNGE_TRY(require_finite(
      backend, 1, DATAMUNGE_INVALID_ARGUMENT, "rbf_features: nonfinite input/centers"));

  const int64_t              dims         = input.shape[1];
  const datamunge_nn_RbfStep normalized[] = {
      {.op = DATAMUNGE_NN_RBF_RESHAPE, .dest = 2, .input = 1, .shape = {1, centers.shape[0], dims}},
      {.op = DATAMUNGE_NN_RBF_RESHAPE, .dest = 3, .input = 0, .shape = {input.shape[0], 1, dims}},
      {.op = DATAMUNGE_NN_RBF_SUBTRACT, .dest = 4, .input = 3, .other = 2},
      {.op = DATAMUNGE_NN_RBF_DIVIDE, .dest = 5, .input = 4, .scalar = width}};
  for (size_t i = 0; i < sizeof(normalized) / sizeof(*normalized); ++i)
    DATAMUNGE_TRY(backend->apply(backend->user, &normalized[i]));
  if (backend->discard)
    for (size_t slot = 5; slot-- > 2;)
      backend->discard(backend->user, slot);

  const datamunge_nn_RbfStep square = {.op = DATAMUNGE_NN_RBF_SQUARE, .dest = 6, .input = 5};
  const datamunge_nn_RbfStep sum    = {.op = DATAMUNGE_NN_RBF_SUM_LAST, .dest = 7, .input = 6};
  DATAMUNGE_TRY(backend->apply(backend->user, &square));
  DATAMUNGE_TRY(backend->apply(backend->user, &sum));
  if (backend->discard)
    backend->discard(backend->user, square.dest);
  DATAMUNGE_TRY(require_finite(
      backend, 7, DATAMUNGE_OVERFLOW, "rbf_features: normalized squared-distance range"));

  const datamunge_nn_RbfStep scale = {
      .op = DATAMUNGE_NN_RBF_SCALE, .dest = 8, .input = 7, .scalar = -0.5};
  const datamunge_nn_RbfStep exp = {.op = DATAMUNGE_NN_RBF_EXP, .dest = 9, .input = 8};
  DATAMUNGE_TRY(backend->apply(backend->user, &scale));
  DATAMUNGE_TRY(backend->apply(backend->user, &exp));
  *out = exp.dest;
  return DATAMUNGE_OK;
}
