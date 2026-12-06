/** @file attention_rollout.h
 *  @brief Residual rollout using a caller's tensor primitives. */
#ifndef DATAMUNGE_NN_ATTENTION_ROLLOUT_H
#define DATAMUNGE_NN_ATTENTION_ROLLOUT_H

#include <datamunge/nn/attention.h>

DATAMUNGE_C_BEGIN

/** @brief Intermediate tensors used by the rollout formula. */
typedef enum datamunge_nn_RolloutSlot {
  DATAMUNGE_NN_ROLLOUT_LAYER,      /**< Current attention weights. */
  DATAMUNGE_NN_ROLLOUT_IDENTITY,   /**< Identity shared across layers. */
  DATAMUNGE_NN_ROLLOUT_TRANSITION, /**< Head mean, residual, then normalized transition. */
  DATAMUNGE_NN_ROLLOUT_ROW_SUM,    /**< Divisor with singleton last axis. */
  DATAMUNGE_NN_ROLLOUT_PRODUCT,    /**< Cumulative transition product. */
  DATAMUNGE_NN_ROLLOUT_SLOTS       /**< Number of workspace slots. */
} datamunge_nn_RolloutSlot;

/** @brief Operations used by the residual rollout formula. */
typedef enum datamunge_nn_RolloutOp {
  DATAMUNGE_NN_ROLLOUT_MEAN_HEADS,    /**< Mean over axis one, removing the axis. */
  DATAMUNGE_NN_ROLLOUT_ADD,           /**< Elementwise addition with broadcasting. */
  DATAMUNGE_NN_ROLLOUT_SUM_KEEP_LAST, /**< Sum over the last axis, retaining it. */
  DATAMUNGE_NN_ROLLOUT_DIV,           /**< Elementwise division with broadcasting. */
  DATAMUNGE_NN_ROLLOUT_MATMUL,        /**< Matrix multiplication over the last two axes. */
  DATAMUNGE_NN_ROLLOUT_COPY           /**< Retain the first operand in the destination slot. */
} datamunge_nn_RolloutOp;

/** @brief Synchronous rollout backend and its caller-owned workspace. */
typedef struct datamunge_nn_RolloutBackend {
  void* user; /**< Opaque caller state. */
  /** @brief Load a layer into LAYER and report its layout. Use a null shape for undefined layers.
   *  The returned dimensions must remain readable until the next load call or return. */
  datamunge_status (*load)(void* user, size_t layer, datamunge_nn_AttentionLayout* layout);
  /** @brief Populate IDENTITY using the supplied size and dtype. */
  datamunge_status (*identity)(void* user, int64_t tokens, int dtype);
  /** @brief Store the operation result in dest. Unary operations ignore rhs.
   *  Read operands before writing dest because it may also be an operand. */
  datamunge_status (*apply)(
      void*                    user,
      datamunge_nn_RolloutOp   op,
      datamunge_nn_RolloutSlot dest,
      datamunge_nn_RolloutSlot lhs,
      datamunge_nn_RolloutSlot rhs);
  /** @brief Retain TRANSITION and PRODUCT for the given layer. */
  datamunge_status (*save)(void* user, size_t layer);
} datamunge_nn_RolloutBackend;

/** @brief Normalize residual attention and multiply transitions across layers.
 *  @param backend Tensor primitives with storage for the rollout slots.
 *  @param count Number of layers, in earlier-to-later order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first callback failure.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_RolloutBackend backend = {0};
 *  datamunge_status status = datamunge_nn_attention_rollout(&backend, 0);
 *  // status is DATAMUNGE_INVALID_ARGUMENT for an empty sequence.
 *  @endcode
 *  @par References
 *  - Abnar and Zuidema (2020), Quantifying Attention Flow in Transformers.
 *    https://aclanthology.org/2020.acl-main.385/
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_attention_rollout(const datamunge_nn_RolloutBackend* backend, size_t count);

DATAMUNGE_C_END
#endif
