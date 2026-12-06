/** @file attention_rollout.c
 *  @brief Native validation and sequencing of residual attention rollout. */

#include <datamunge/nn/attention_rollout.h>

/** @brief Working transition slot. */
#define TRANSITION DATAMUNGE_NN_ROLLOUT_TRANSITION
/** @brief Working row-normalization slot. */
#define ROW_SUM DATAMUNGE_NN_ROLLOUT_ROW_SUM
/** @brief Cumulative transition slot. */
#define PRODUCT DATAMUNGE_NN_ROLLOUT_PRODUCT

/** @brief Execute a rollout primitive and propagate its first failure. */
#define APPLY(op, dest, lhs, rhs) \
  DATAMUNGE_TRY(backend->apply(backend->user, DATAMUNGE_NN_ROLLOUT_##op, dest, lhs, rhs))

datamunge_status datamunge_nn_attention_rollout(
    const datamunge_nn_RolloutBackend* backend,
    size_t                             count) {
  if (count == 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "Expected a nonempty sequence of attention layers");
  if (!backend || !backend->load || !backend->identity || !backend->apply || !backend->save)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention_rollout: incomplete backend");
  datamunge_nn_AttentionLayout layout;
  DATAMUNGE_TRY(backend->load(backend->user, 0, &layout));
  if (layout.shape.rank != 4 || !layout.shape.dims)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "Expected a nonempty sequence of attention layers");

  const int64_t batch = layout.shape.dims[0], tokens = layout.shape.dims[2];
  const int     dtype = layout.dtype;
  if (batch < 1 || tokens < 1 || (dtype != DATAMUNGE_NN_FLOAT32 && dtype != DATAMUNGE_NN_FLOAT64))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "Expected positive attention dimensions and floating weights");
  DATAMUNGE_TRY(backend->identity(backend->user, tokens, dtype));

  for (size_t layer = 0; layer < count; ++layer) {
    if (layer > 0)
      DATAMUNGE_TRY(backend->load(backend->user, layer, &layout));
    const int64_t* dims = layout.shape.dims;
    if (!dims || layout.shape.rank != 4 || dims[0] != batch || dims[1] < 1 || dims[2] != tokens ||
        dims[3] != tokens || layout.dtype != dtype)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Incompatible attention weights");

    APPLY(MEAN_HEADS, TRANSITION, DATAMUNGE_NN_ROLLOUT_LAYER, DATAMUNGE_NN_ROLLOUT_LAYER);
    APPLY(ADD, TRANSITION, TRANSITION, DATAMUNGE_NN_ROLLOUT_IDENTITY);
    APPLY(SUM_KEEP_LAST, ROW_SUM, TRANSITION, TRANSITION);
    APPLY(DIV, TRANSITION, TRANSITION, ROW_SUM);
    if (layer == 0) {
      APPLY(COPY, PRODUCT, TRANSITION, TRANSITION);
    } else {
      APPLY(MATMUL, PRODUCT, TRANSITION, PRODUCT);
    }
    DATAMUNGE_TRY(backend->save(backend->user, layer));
  }
  return DATAMUNGE_OK;
}
