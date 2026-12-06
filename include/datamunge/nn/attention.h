/** @file attention.h
 *  @brief Packed CPU scaled dot-product attention and its first-order derivative. */
#ifndef DATAMUNGE_NN_ATTENTION_H
#define DATAMUNGE_NN_ATTENTION_H

#include <datamunge/nn/dtype.h>
#include <datamunge/nn/shape.h>

DATAMUNGE_C_BEGIN

/** @brief Strided mask or additive bias broadcast over attention scores. */
typedef struct datamunge_nn_AttentionRead {
  const void* data; /**< Base storage, or NULL for no mask or bias. */
  const int64_t*
      batch_offsets; /**< One offset per batch in elements, or NULL for a shared offset of zero. */
  int64_t query_stride; /**< Signed element stride between queries. */
  int64_t key_stride;   /**< Signed element stride between keys. */
} datamunge_nn_AttentionRead;

/** @brief Dense batch of independent attention problems sharing dimensions and dtype. */
typedef struct datamunge_nn_AttentionProblem {
  int64_t                    batches;     /**< Number of independent leading-axis batches. */
  int64_t                    queries;     /**< Query rows per batch. */
  int64_t                    keys;        /**< Key and value rows per batch. */
  int64_t                    key_width;   /**< Positive query/key feature count. */
  int64_t                    value_width; /**< Value and output feature count. */
  int                        dtype;       /**< DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64. */
  double                     scale;       /**< Score multiplier before the additive bias. */
  bool                       causal;      /**< Align causal visibility at the bottom right. */
  const void*                query;       /**< Dense [batches, queries, key_width]. */
  const void*                key;         /**< Dense [batches, keys, key_width]. */
  const void*                value;       /**< Dense [batches, keys, value_width]. */
  datamunge_nn_AttentionRead bias;        /**< Optional additive bias, in the problem's dtype. */
  datamunge_nn_AttentionRead keep;        /**< Optional byte mask, nonzero to keep an entry. */
} datamunge_nn_AttentionProblem;

/** @brief Run blocked online-softmax attention without materializing its score matrix.
 *
 *  A query with no visible key gives a zero output and positive infinity in
 *  the saved log-sum-exp. Callers must provide in-bounds mask and bias views.
 *  Nonempty destination buffers must be disjoint from the inputs and each other.
 *  @param problem Packed CPU attention operands.
 *  @param output Dense [batches, queries, value_width] in the problem dtype.
 *  @param logsumexp Dense [batches, queries] in the problem dtype.
 *  @return DATAMUNGE_OK or an argument, allocation, overflow, or backend error.
 *  @par Example
 *  @code{.c}
 *  const float q[] = {1}, k[] = {1}, v[] = {3};
 *  const datamunge_nn_AttentionProblem p = {
 *      .batches = 1, .queries = 1, .keys = 1, .key_width = 1, .value_width = 1,
 *      .dtype = DATAMUNGE_NN_FLOAT32, .scale = 1, .query = q, .key = k, .value = v};
 *  float output, logsumexp;
 *  datamunge_nn_attention_forward(&p, &output, &logsumexp);
 *  // output is 3 and logsumexp is 1.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_attention_forward(
    const datamunge_nn_AttentionProblem* problem,
    void*                                output,
    void*                                logsumexp);

/** @brief Differentiate blocked attention while recomputing its score tiles.
 *
 *  Call with the same operands and mask views used for forward evaluation.
 *  All gradients have the shape and dtype of the operand they differentiate.
 *  Callers supply all nonempty gradient destinations, disjoint from the inputs.
 *  @param problem Same attention problem used in the forward pass.
 *  @param output Forward output.
 *  @param logsumexp Saved forward log-sum-exp.
 *  @param gradient Incoming gradient of output.
 *  @param query_gradient Destination for the query gradient.
 *  @param key_gradient Destination for the key gradient.
 *  @param value_gradient Destination for the value gradient.
 *  @return DATAMUNGE_OK or an argument, allocation, overflow, or backend error.
 *  @par Example
 *  @code{.c}
 *  const float q[] = {1}, k[] = {1}, v[] = {3}, dy[] = {2};
 *  const datamunge_nn_AttentionProblem p = {
 *      .batches = 1, .queries = 1, .keys = 1, .key_width = 1, .value_width = 1,
 *      .dtype = DATAMUNGE_NN_FLOAT32, .scale = 1, .query = q, .key = k, .value = v};
 *  float y, lse, dq, dk, dv;
 *  datamunge_nn_attention_forward(&p, &y, &lse);
 *  datamunge_nn_attention_backward(&p, &y, &lse, dy, &dq, &dk, &dv);
 *  // dq and dk are zero, and dv is 2.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_attention_backward(
    const datamunge_nn_AttentionProblem* problem,
    const void*                          output,
    const void*                          logsumexp,
    const void*                          gradient,
    void*                                query_gradient,
    void*                                key_gradient,
    void*                                value_gradient);

/** @brief Storage slots shared by the native formulas and their Tensor adapter. */
typedef enum datamunge_nn_AttentionSlot {
  DATAMUNGE_NN_ATTN_Q,       /**< Query operand. */
  DATAMUNGE_NN_ATTN_K,       /**< Key operand. */
  DATAMUNGE_NN_ATTN_V,       /**< Value operand. */
  DATAMUNGE_NN_ATTN_BIAS,    /**< Optional additive bias. */
  DATAMUNGE_NN_ATTN_KEEP,    /**< Optional Boolean keep mask. */
  DATAMUNGE_NN_ATTN_GO,      /**< Incoming output gradient. */
  DATAMUNGE_NN_ATTN_MASK,    /**< Combined causal and explicit keep mask. */
  DATAMUNGE_NN_ATTN_WEIGHTS, /**< Scores, then normalized attention weights. */
  DATAMUNGE_NN_ATTN_WORK,    /**< Temporary row flags, dropout or softmax derivative. */
  DATAMUNGE_NN_ATTN_AUX,     /**< Temporary gradient for the weights. */
  DATAMUNGE_NN_ATTN_OUT,     /**< Forward output. */
  DATAMUNGE_NN_ATTN_DQ,      /**< Query gradient. */
  DATAMUNGE_NN_ATTN_DK,      /**< Key gradient. */
  DATAMUNGE_NN_ATTN_DV,      /**< Value gradient. */
  DATAMUNGE_NN_ATTN_DB,      /**< Bias gradient. */
  DATAMUNGE_NN_ATTN_SLOTS    /**< Number of workspace slots. */
} datamunge_nn_AttentionSlot;

/** @brief Tensor primitives with a backend-defined execution and recording policy. */
typedef enum datamunge_nn_AttentionOp {
  DATAMUNGE_NN_ATTN_CAUSAL_MASK, /**< Build a causal keep mask for the supplied query and key axes.
                                  */
  DATAMUNGE_NN_ATTN_AND,         /**< Compute the intersection of two keep masks. */
  DATAMUNGE_NN_ATTN_ADD,         /**< Add two tensors. */
  DATAMUNGE_NN_ATTN_SUB,         /**< Subtract the second tensor from the first. */
  DATAMUNGE_NN_ATTN_MUL,         /**< Multiply two tensors elementwise. */
  DATAMUNGE_NN_ATTN_SCALE,       /**< Multiply by the supplied scalar. */
  DATAMUNGE_NN_ATTN_MATMUL,      /**< Multiply two matrices with neither operand transposed. */
  DATAMUNGE_NN_ATTN_MATMUL_TN,   /**< Multiply with the first operand transposed. */
  DATAMUNGE_NN_ATTN_MATMUL_NT,   /**< Multiply with the second operand transposed. */
  DATAMUNGE_NN_ATTN_EXCLUDE, /**< Replace scores outside the keep mask with the supplied scalar. */
  DATAMUNGE_NN_ATTN_SOFTMAX, /**< Normalize the last axis. */
  DATAMUNGE_NN_ATTN_ANY,     /**< Reduce the last axis of the mask with its dimension retained. */
  DATAMUNGE_NN_ATTN_KEEP_ROWS,   /**< Multiply by row flags cast to the weights' dtype. */
  DATAMUNGE_NN_ATTN_SUM_LAST,    /**< Sum along the last axis with its dimension retained. */
  DATAMUNGE_NN_ATTN_SUM_TO,      /**< Sum to the second operand's shape. */
  DATAMUNGE_NN_ATTN_DROPOUT,     /**< Apply training dropout at the supplied rate. */
  DATAMUNGE_NN_ATTN_FLOATING,    /**< Cast to the floating type used for the second operand. */
  DATAMUNGE_NN_ATTN_AS_FLOATING, /**< Read the first operand in the second operand's floating type.
                                  */
  DATAMUNGE_NN_ATTN_DOUBLE,      /**< Convert explicit positions to double. */
  DATAMUNGE_NN_ATTN_EXPAND_LAST, /**< Add a singleton last dimension for frequency broadcasting. */
  DATAMUNGE_NN_ATTN_EXPAND_HEAD, /**< Add a singleton head axis for per-example positions. */
  DATAMUNGE_NN_ATTN_COS,         /**< Compute the cosine of each angle. */
  DATAMUNGE_NN_ATTN_SIN,         /**< Compute the sine of each angle. */
  DATAMUNGE_NN_ATTN_ROTATE_HALF, /**< Swap halves and negate the new first half. */
  DATAMUNGE_NN_ATTN_ROTATE_PAIR, /**< Swap interleaved columns and negate the new first in each
                                    pair. */
  DATAMUNGE_NN_ATTN_KEEP_INPUT,  /**< Convert a Boolean or integral input to the keep predicate. */
  DATAMUNGE_NN_ATTN_ADDITIVE_SELECT /**< Select zero or the requested additive fill in the output
                                       dtype. */
} datamunge_nn_AttentionOp;

/** @brief Execute one primitive on existing slots and store the result.
 *  @param user Caller workspace.
 *  @param op Operation requested by the native formula.
 *  @param dest Slot that receives the result, possibly equal to an operand slot.
 *  @param lhs First input slot.
 *  @param rhs Second input slot, unused by unary operations.
 *  @param number Scalar argument for scale, exclusion, or dropout operations.
 *  @return DATAMUNGE_OK or a caller status to stop the formula.
 */
typedef datamunge_status (*datamunge_nn_AttentionApply)(
    void*                      user,
    datamunge_nn_AttentionOp   op,
    datamunge_nn_AttentionSlot dest,
    datamunge_nn_AttentionSlot lhs,
    datamunge_nn_AttentionSlot rhs,
    double                     number);

/** @brief Return whether every row flag in the given slot is true. */
typedef datamunge_status (
    *datamunge_nn_AttentionAll)(void* user, datamunge_nn_AttentionSlot source, bool* all);

/** @brief Synchronous adapter to the caller's tensor and graph recording primitives. */
typedef struct datamunge_nn_AttentionBackend {
  void*                       user;  /**< Caller-owned workspace. */
  datamunge_nn_AttentionApply apply; /**< Primitive evaluation and result storage. */
  datamunge_nn_AttentionAll   all;   /**< Read the scalar result of checking the row flags. */
} datamunge_nn_AttentionBackend;

/** @brief Reuse masked softmax for any score source, including learned attention.
 *  Populate WEIGHTS with scores and supply BIAS and KEEP when selected. A fully excluded
 *  row produces zero weights. The normalized result replaces WEIGHTS.
 *  @param backend Synchronous tensor backend. Supply its all callback when has_keep is true.
 *  @param has_bias Whether the BIAS slot contains an additive score tensor.
 *  @param has_keep Whether the KEEP slot contains a Boolean inclusion tensor.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first callback error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_AttentionBackend backend = {0};
 *  // Set backend.apply and populate WEIGHTS before requesting normalization.
 *  datamunge_nn_attention_masked_softmax(&backend, false, false); // Missing callback.
 *  @endcode
 *  @see datamunge_nn_attention_plain_formula()
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_attention_masked_softmax(
    const datamunge_nn_AttentionBackend* backend,
    bool                                 has_bias,
    bool                                 has_keep);

/** @brief Execute the graph for materialized scaled dot-product attention.
 *  Read Q, K, V and any declared mask slots. Write OUT and the pre-dropout WEIGHTS.
 *  Callbacks execute synchronously. The formula stops after the first callback error.
 *  @param backend Supplies tensor primitives and, for Boolean masks, a row predicate.
 *  @param has_bias Whether BIAS contains an additive score tensor.
 *  @param has_keep Whether KEEP contains a Boolean inclusion tensor.
 *  @param causal Apply bottom-right aligned causality.
 *  @param scale Multiply the dot products by this value before masking.
 *  @param dropout Training dropout in [0, 1). A zero rate performs no draw.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first callback error.
 *  @par Example
 *  @code{.c}
 *  #include <datamunge/nn/attention.h>
 *  static datamunge_status one_key(
 *      void* user, datamunge_nn_AttentionOp op, datamunge_nn_AttentionSlot out,
 *      datamunge_nn_AttentionSlot a, datamunge_nn_AttentionSlot b, double number) {
 *    double* slot = user;
 *    switch (op) {
 *      case DATAMUNGE_NN_ATTN_MATMUL_NT:
 *      case DATAMUNGE_NN_ATTN_MATMUL: slot[out] = slot[a] * slot[b]; break;
 *      case DATAMUNGE_NN_ATTN_SCALE: slot[out] = slot[a] * number; break;
 *      case DATAMUNGE_NN_ATTN_SOFTMAX: slot[out] = 1; break;
 *      default: return DATAMUNGE_UNSUPPORTED;
 *    }
 *    return DATAMUNGE_OK;
 *  }
 *  int main(void) {
 *    double slot[DATAMUNGE_NN_ATTN_SLOTS] = {
 *        [DATAMUNGE_NN_ATTN_Q] = 2, [DATAMUNGE_NN_ATTN_K] = 4, [DATAMUNGE_NN_ATTN_V] = 7};
 *    const datamunge_nn_AttentionBackend backend = {.user = slot, .apply = one_key};
 *    return datamunge_nn_attention_plain_formula(&backend, false, false, false, 0.5, 0)
 *        != DATAMUNGE_OK || slot[DATAMUNGE_NN_ATTN_OUT] != 7;
 *  }
 *  @endcode
 *  @see datamunge_nn_attention_forward(), datamunge_nn_attention_backward_formula()
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_attention_plain_formula(
    const datamunge_nn_AttentionBackend* backend,
    bool                                 has_bias,
    bool                                 has_keep,
    bool                                 causal,
    double                               scale,
    double                               dropout);

/** @brief Execute the recorded derivative for higher-order or additive-bias gradients.
 *  Supply Q, K, V, and GO (the output gradient) and any selected mask inputs.
 *  The formula recomputes the weights without dropout, then writes requested DQ, DK, DV and DB
 * slots.
 *  @param backend Supplies differentiable tensor primitives and the optional mask predicate.
 *  @param has_bias Whether BIAS contains an additive score tensor.
 *  @param has_keep Whether KEEP contains a Boolean inclusion tensor.
 *  @param causal Reapply bottom-right aligned causality.
 *  @param scale Same score multiplier as forward.
 *  @param need_q Write the query derivative.
 *  @param need_k Write the key derivative.
 *  @param need_v Write the value derivative.
 *  @param need_bias Write the bias derivative reduced to the original BIAS shape.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first callback error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_AttentionBackend backend = {0};
 *  // With a configured backend, this requests DV only.
 *  datamunge_nn_attention_backward_formula(&backend, false, false, false, 1,
 *                                         false, false, true, false);
 *  @endcode
 *  @see datamunge_nn_attention_backward()
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_attention_backward_formula(
    const datamunge_nn_AttentionBackend* backend,
    bool                                 has_bias,
    bool                                 has_keep,
    bool                                 causal,
    double                               scale,
    bool                                 need_q,
    bool                                 need_k,
    bool                                 need_v,
    bool                                 need_bias);

/** @brief Schedule rotation with explicit differentiable positions or precomputed angle tables.
 *  Store the input in Q. With explicit positions, place positions in K and repeated
 *  inverse frequencies in V. Otherwise K and V are the cosine and sine tables.
 *  The rotated tensor is written to OUT.
 *  @param backend Supplies tensor primitives, including the signed pair permutations.
 *  @param half_split Pair corresponding columns of both halves rather than adjacent columns.
 *  @param explicit_positions Differentiate through positions supplied in K.
 *  @param broadcast_heads Insert a head axis for explicit positions shaped [N, T].
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first callback error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_AttentionBackend backend = {0};
 *  // After setting up the backend and K/V tables, this selects interleaved pairs.
 *  datamunge_nn_apply_rotary_formula(&backend, false, false, false);
 *  @endcode
 *  @see datamunge_nn_rotary_tables(), datamunge_nn_rotary_frequencies()
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_apply_rotary_formula(
    const datamunge_nn_AttentionBackend* backend,
    bool                                 half_split,
    bool                                 explicit_positions,
    bool                                 broadcast_heads);

/** @brief Compose a keep predicate into a numeric additive mask.
 *  Put the original Boolean or integral mask in DATAMUNGE_NN_ATTN_KEEP. The adapter
 *  chooses the output dtype when evaluating the selection. The result is in DATAMUNGE_NN_ATTN_OUT.
 *  @param backend Supplies the keep conversion and numeric selection primitives.
 *  @param value Fill value at excluded positions.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing callback, or a callback error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_AttentionBackend missing = {0};
 *  datamunge_nn_additive_mask_formula(&missing, -1e9); // DATAMUNGE_INVALID_ARGUMENT.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_additive_mask_formula(const datamunge_nn_AttentionBackend* backend, double value);

/** @brief Check a token ID input and supply the comparison scalar and output layout.
 *  The mask keeps entries unequal to the padding ID, using scalar conversion as in the Tensor API.
 *  @param input Shape of a two-dimensional [N, tokens] ID tensor.
 *  @param pad_id Padding token to exclude.
 *  @param shape Receives the four output dimensions.
 *  @param compare Receives the padding ID rounded to a double for the scalar comparison.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  int64_t ids[] = {4, 9}, output[4];
 *  double compare;
 *  datamunge_nn_token_mask_plan((datamunge_nn_ShapeSpan){ids, 2}, 1, output, &compare);
 *  // Output shape is {4, 1, 1, 9} and compare is 1.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_token_mask_plan(
    datamunge_nn_ShapeSpan input,
    int64_t                pad_id,
    int64_t                shape[4],
    double*                compare);

/** @brief Resolve the packed shape before transposing split heads.
 *  @param input Input shape [N, T, features].
 *  @param heads Positive head count dividing the input feature count.
 *  @param output Receives the pre-transposition dimensions [N, T, heads, features / heads].
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  int64_t input[] = {2, 5, 8}, split[4];
 *  datamunge_nn_split_heads_shape((datamunge_nn_ShapeSpan){input, 3}, 4, split);
 *  // The packed dimensions are {2, 5, 4, 2}.
 *  @endcode
 *  @see datamunge_nn_merge_heads_shape()
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_split_heads_shape(datamunge_nn_ShapeSpan input, int64_t heads, int64_t output[4]);

/** @brief Resolve the merged shape after putting time before heads.
 *  @param input Original shape [N, heads, T, head_width].
 *  @param output Receives the merged dimensions [N, T, heads * head_width].
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t input[] = {2, 4, 5, 2}, merged[3];
 *  datamunge_nn_merge_heads_shape((datamunge_nn_ShapeSpan){input, 4}, merged);
 *  // The merged shape is {2, 5, 8}.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_merge_heads_shape(datamunge_nn_ShapeSpan input, int64_t output[3]);

/** @brief Operations requiring Tensor shape changes or learned layer state. */
typedef enum datamunge_nn_AttentionLayerOp {
  DATAMUNGE_NN_ATTN_LAYER_PARAMETER, /**< Fetch or initialize a named parameter. */
  DATAMUNGE_NN_ATTN_LAYER_RESHAPE,   /**< Reshape to the supplied dimensions. */
  DATAMUNGE_NN_ATTN_LAYER_EXPAND,    /**< Insert a singleton dimension at the supplied axis. */
  DATAMUNGE_NN_ATTN_LAYER_BIAS_ADD,  /**< Apply the existing last-axis learned bias operation. */
  DATAMUNGE_NN_ATTN_LAYER_SPLIT,     /**< Split the feature axis into the supplied head count. */
  DATAMUNGE_NN_ATTN_LAYER_MERGE,     /**< Fold the head axes into features. */
  DATAMUNGE_NN_ATTN_LAYER_ROTATE,    /**< Apply rotary embeddings at the supplied cache offset. */
  DATAMUNGE_NN_ATTN_LAYER_APPEND, /**< Update the attached key/value cache and both operand slots.
                                   */
  DATAMUNGE_NN_ATTN_LAYER_REPEAT, /**< Replicate grouped heads by the supplied factor. */
  DATAMUNGE_NN_ATTN_LAYER_ATTEND, /**< Apply scaled attention with the supplied training dropout. */
  DATAMUNGE_NN_ATTN_LAYER_TANH,   /**< Apply the additive score nonlinearity. */
  DATAMUNGE_NN_ATTN_LAYER_MASK,   /**< Convert the optional user mask to the operand slot in the
                                     supplied mode. */
  DATAMUNGE_NN_ATTN_LAYER_BUCKETS, /**< Materialize the requested relative-position bucket table. */
  DATAMUNGE_NN_ATTN_LAYER_GATHER,  /**< Gather learned rows along the first axis. */
  DATAMUNGE_NN_ATTN_LAYER_HEADS_FIRST /**< Move the last dimension of a bias table to the first
                                         position. */
} datamunge_nn_AttentionLayerOp;

/** @brief Initializer policies for learned attention and position parameters. */
typedef enum datamunge_nn_AttentionLayerInit {
  DATAMUNGE_NN_ATTN_LAYER_PROJECTION, /**< Use the caller's projection initializer. */
  DATAMUNGE_NN_ATTN_LAYER_ZEROS,      /**< Initialize learned biases to zero. */
  DATAMUNGE_NN_ATTN_LAYER_GLOROT,     /**< Use Glorot uniform for additive attention. */
  DATAMUNGE_NN_ATTN_LAYER_NORMAL /**< Draw a learned positional table with the supplied standard
                                    deviation. */
} datamunge_nn_AttentionLayerInit;

/** @brief Borrowed instruction for a single synchronous layer operation. */
typedef struct datamunge_nn_AttentionLayerStep {
  datamunge_nn_AttentionLayerOp op;     /**< Operation to perform. */
  datamunge_nn_AttentionSlot    dest;   /**< Destination slot. */
  datamunge_nn_AttentionSlot    a;      /**< First operand slot. */
  datamunge_nn_AttentionSlot    b;      /**< Second operand slot. */
  datamunge_nn_ShapeSpan        shape;  /**< Shape for reshape or parameter lookup. */
  const char*                   suffix; /**< Parameter name appended to the layer's prefix. */
  int64_t index;  /**< Axis, layout count, offset, initializer, or mask flag. */
  double  number; /**< Optional scalar argument. */
} datamunge_nn_AttentionLayerStep;

/** @brief Evaluate one layer operation, borrowing its shape only for the callback. */
typedef datamunge_status (
    *datamunge_nn_AttentionLayerApply)(void* user, const datamunge_nn_AttentionLayerStep* step);

/** @brief Borrow the live shape of the indicated result slot. */
typedef datamunge_nn_ShapeSpan (
    *datamunge_nn_AttentionLayerShape)(void* user, datamunge_nn_AttentionSlot slot);

/** @brief Read the current cache length after parameter initialization. */
typedef int64_t (*datamunge_nn_AttentionCacheLength)(void* user);

/** @brief Tensor math and storage operations available to the learned formulas. */
typedef struct datamunge_nn_AttentionLayerBackend {
  datamunge_nn_AttentionBackend     math;  /**< Shared Tensor primitives and the row predicate. */
  datamunge_nn_AttentionLayerApply  apply; /**< Layer-specific operations and parameter access. */
  datamunge_nn_AttentionLayerShape  shape; /**< Dynamic result shape lookup. */
  datamunge_nn_AttentionCacheLength cache_length; /**< Current cache offset, if one is attached. */
} datamunge_nn_AttentionLayerBackend;

/** @brief Native control options for the multi-head attention formula. */
typedef struct datamunge_nn_AttentionLayerOptions {
  int64_t heads;    /**< Query head count. */
  int64_t kv_heads; /**< Requested key/value head count, zero or negative for the default. */
  double  dropout;  /**< Requested training dropout. */
  bool    bias;     /**< Request learned projection biases. */
  bool    rotary;   /**< Rotate query and key heads. */
  bool    cache;    /**< Append new keys and values before attention. */
  bool    training; /**< Apply dropout when enabled. */
} datamunge_nn_AttentionLayerOptions;

/** @brief Schedule projections, grouped head expansion, attention, and output projection.
 *  Read Q, K and V from the backend. The parameter callback receives suffixes
 *  in creation order. The attend callback uses the options supplied by the adapter
 *  for masking and implementation and publishes OUT and any requested WEIGHTS.
 *  @param backend Supplies the matrix and layer operations, shape lookup, and any cache length
 * callback.
 *  @param q Query input shape [N, Tq, model_width].
 *  @param k Key input shape [N, Tk, key_features].
 *  @param v Value input shape [N, Tk, value_features].
 *  @param options Projection and head options.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first callback error.
 *  @par Example
 *  @code{.c}
 *  int64_t q[] = {1, 3, 8};
 *  datamunge_nn_ShapeSpan input = {q, 3};
 *  datamunge_nn_AttentionLayerOptions options = {.heads = 4, .kv_heads = 2};
 *  // A configured backend runs four query heads using two key/value heads.
 *  datamunge_nn_multi_head_formula(NULL, input, input, input, options); // Missing backend.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_multi_head_formula(
    const datamunge_nn_AttentionLayerBackend* backend,
    datamunge_nn_ShapeSpan                    q,
    datamunge_nn_ShapeSpan                    k,
    datamunge_nn_ShapeSpan                    v,
    datamunge_nn_AttentionLayerOptions        options);

/** @brief Schedule learned additive scores and their normalized value mixture.
 *  Populate Q, K, V and the optional user KEEP slot. The formula writes OUT and WEIGHTS.
 *  @param backend Supplies primitive operations and learned parameter access.
 *  @param q Query shape [N, query_features].
 *  @param k Key shape [N, T, key_features].
 *  @param v Value shape [N, T, value_features].
 *  @param units Positive width of the learned score representation.
 *  @param mask_dtype Mask type code, or -1 without a mask.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first callback error.
 *  @par Example
 *  @code{.c}
 *  int64_t query[] = {2, 4}, entries[] = {2, 5, 6};
 *  datamunge_nn_ShapeSpan q = {query, 2}, kv = {entries, 3};
 *  // With a configured backend this requests a width-8 score network without a mask.
 *  datamunge_nn_additive_attention_formula(NULL, q, kv, kv, 8, -1);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_additive_attention_formula(
    const datamunge_nn_AttentionLayerBackend* backend,
    datamunge_nn_ShapeSpan                    q,
    datamunge_nn_ShapeSpan                    k,
    datamunge_nn_ShapeSpan                    v,
    int64_t                                   units,
    int                                       mask_dtype);

/** @brief Initialize or retrieve the requested learned absolute positions.
 *  The adapter receives a single normal parameter request for /pos in the OUT slot.
 *  @param backend Supplies the learned parameter callback.
 *  @param length Number of stored positions.
 *  @param width Feature width of each position.
 *  @param stddev Standard deviation for the normal initializer.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the parameter callback error.
 *  @par Example
 *  @code{.c}
 *  // A configured backend will receive a /pos request of shape [100, 16].
 *  datamunge_nn_learned_position_formula(NULL, 100, 16, 0.02);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_learned_position_formula(
    const datamunge_nn_AttentionLayerBackend* backend,
    int64_t                                   length,
    int64_t                                   width,
    double                                    stddev);

/** @brief Initialize learned relative biases and gather their score positions.
 *  The parameter callback supplies /rel_bias with shape [buckets, heads]. The
 *  bucket instruction carries [queries, keys, buckets, max_distance] in its
 *  shape span and the bidirectional flag in index. The result in OUT is [heads, queries, keys].
 *  @param backend Supplies layer callbacks for parameter access, bucket indices and gathering.
 *  @param queries Query sequence length.
 *  @param keys Key sequence length.
 *  @param buckets Number of learned buckets.
 *  @param heads Number of attention heads.
 *  @param bidirectional Use separate buckets for past and future.
 *  @param max_distance Distance at which the bucket index saturates.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or the first callback
 * error.
 *  @par Example
 *  @code{.c}
 *  // A configured backend will look up four heads of biases for each of 16 buckets.
 *  datamunge_nn_relative_bias_formula(NULL, 3, 5, 16, 4, true, 32);
 *  @endcode
 *  @see datamunge_nn_relative_position_buckets()
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_relative_bias_formula(
    const datamunge_nn_AttentionLayerBackend* backend,
    int64_t                                   queries,
    int64_t                                   keys,
    int64_t                                   buckets,
    int64_t                                   heads,
    bool                                      bidirectional,
    int64_t                                   max_distance);

/** @brief Fill a row-major keep mask whose last query aligns with the last key.
 *  @param queries Nonnegative query count.
 *  @param keys Nonnegative key count.
 *  @param output Caller-owned [queries, keys] Boolean buffer, nullable when empty.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  bool keep[4];
 *  datamunge_nn_causal_keep_mask(2, 2, keep);
 *  // The first row is {true, false} and the second is {true, true}.
 *  @endcode
 *  @see datamunge_nn_causal_padding_keep_mask()
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_causal_keep_mask(int64_t queries, int64_t keys, bool* output);

/** @brief Fill a keep mask from per-batch valid prefix lengths.
 *  Positions less than the length are kept. Lengths below zero or above keys act as
 *  empty or full prefixes, respectively. Use disjoint input and output buffers.
 *  @param batches Nonnegative batch count.
 *  @param keys Nonnegative key count.
 *  @param lengths One length per batch, starting at logical batch zero.
 *  @param stride Signed stride between length elements. The caller ensures the view is in bounds.
 *  @param output Caller-owned [batches, keys] Boolean buffer, nullable when empty.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t length[] = {2};
 *  bool keep[3];
 *  datamunge_nn_padding_keep_mask(1, 3, length, 1, keep);
 *  // The row is {true, true, false}.
 *  @endcode
 *  @see datamunge_nn_causal_padding_keep_mask()
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_padding_keep_mask(
    int64_t        batches,
    int64_t        keys,
    const int64_t* lengths,
    int64_t        stride,
    bool*          output);

/** @brief Fill a causal self-attention mask and exclude padding on both axes.
 *  Use disjoint input and output buffers.
 *  @param batches Positive batch count.
 *  @param tokens Positive padded sequence length.
 *  @param lengths One length in [0, tokens] per batch, starting at logical batch zero.
 *  @param stride Signed stride between length elements. The caller ensures the view is in bounds.
 *  @param output Caller-owned [batches, tokens, tokens] Boolean buffer.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t length[] = {1};
 *  bool keep[4];
 *  datamunge_nn_causal_padding_keep_mask(1, 2, length, 1, keep);
 *  // Only keep[0] is true.
 *  @endcode
 *  @see datamunge_nn_padding_keep_mask()
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_causal_padding_keep_mask(
    int64_t        batches,
    int64_t        tokens,
    const int64_t* lengths,
    int64_t        stride,
    bool*          output);

/** @brief Borrow a tensor's dimensions and linear element type for cache planning. */
typedef struct datamunge_nn_AttentionLayout {
  datamunge_nn_ShapeSpan shape; /**< Logical or backing storage dimensions. */
  int                    dtype; /**< Element type from datamunge_nn_DType. */
} datamunge_nn_AttentionLayout;

/** @brief Metadata describing the current key and value buffers. */
typedef struct datamunge_nn_KvCacheState {
  int64_t                      length;   /**< Number of logically visible tokens. */
  bool                         buffered; /**< Whether axis two describes reserved capacity. */
  datamunge_nn_AttentionLayout keys;     /**< Optional key buffer metadata. */
  datamunge_nn_AttentionLayout values;   /**< Optional value buffer metadata. */
} datamunge_nn_KvCacheState;

/** @brief Storage action to take for a validated cache append. */
typedef enum datamunge_nn_KvCacheAction {
  DATAMUNGE_NN_KV_REPLACE, /**< Retain the initial recorded tensors. */
  DATAMUNGE_NN_KV_CONCAT,  /**< Record concatenation along the time axis. */
  DATAMUNGE_NN_KV_GROW,    /**< Allocate larger inference buffers and copy the visible prefix. */
  DATAMUNGE_NN_KV_WRITE    /**< Write into the reserved inference tensors. */
} datamunge_nn_KvCacheAction;

/** @brief Storage action and extents for a single key/value cache append. */
typedef struct datamunge_nn_KvCachePlan {
  datamunge_nn_KvCacheAction action; /**< Operation to perform before publishing the new length. */
  int64_t                    length; /**< Visible length after the append succeeds. */
  int64_t                    capacity; /**< Time-axis length of the resulting buffers. */
} datamunge_nn_KvCachePlan;

/** @brief Validate append layouts and plan recorded concatenation or inference buffer growth.
 *  Callers retain the old state until both updates have succeeded. The plan contains
 *  no borrowed references and can be copied.
 *  @param keys New [N, heads, tokens, features] key layout.
 *  @param values New [N, heads, tokens, features] value layout with the same token count.
 *  @param state Current storage, or NULL for an empty cache.
 *  @param record Retain a graph of the concatenated tensors when true.
 *  @param plan Receives the planned action and new extents on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t shape[] = {1, 2, 3, 8};
 *  datamunge_nn_AttentionLayout layout = {{shape, 4}, DATAMUNGE_NN_FLOAT32};
 *  datamunge_nn_KvCachePlan plan;
 *  datamunge_nn_kv_cache_plan(layout, layout, NULL, false, &plan);
 *  // The first inference append grows capacity to 16 and exposes 3 tokens.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_kv_cache_plan(
    datamunge_nn_AttentionLayout     keys,
    datamunge_nn_AttentionLayout     values,
    const datamunge_nn_KvCacheState* state,
    bool                             record,
    datamunge_nn_KvCachePlan*        plan);

/** @brief Pair arrangement along the last axis of a rotary embedding. */
typedef enum datamunge_nn_RotaryLayout {
  DATAMUNGE_NN_ROTARY_INTERLEAVED, /**< Pair consecutive columns. */
  DATAMUNGE_NN_ROTARY_HALF_SPLIT   /**< Pair corresponding columns of the two halves. */
} datamunge_nn_RotaryLayout;

/** @brief Fill a row-major sinusoidal position table.
 *  @param rows Number of positions, which can be zero.
 *  @param width Even number of features, at least two.
 *  @param base Finite positive base used to space the frequencies.
 *  @param offset Nonnegative first position.
 *  @param output Caller-owned buffer for rows times width doubles, nullable when empty.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  double table[2];
 *  datamunge_nn_sinusoidal_encoding(1, 2, 10000, 0, table);
 *  // The first row is {0, 1}.
 *  @endcode
 *  @par References
 *  - Vaswani et al. (2017), Attention Is All You Need, https://arxiv.org/abs/1706.03762
 *  @see datamunge_nn_rotary_tables()
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_sinusoidal_encoding(
    int64_t rows,
    int64_t width,
    double  base,
    int64_t offset,
    double* output);

/** @brief Fill inverse frequencies, repeated in the two columns of each rotary pair.
 *  @param width Even number of features, at least two.
 *  @param base Finite positive frequency base.
 *  @param layout Pair arrangement from datamunge_nn_RotaryLayout.
 *  @param output Caller-owned buffer of width doubles.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  double frequencies[4];
 *  datamunge_nn_rotary_frequencies(4, 10000, DATAMUNGE_NN_ROTARY_INTERLEAVED, frequencies);
 *  // The frequencies are {1, 1, 0.01, 0.01}.
 *  @endcode
 *  @par References
 *  - Su et al. (2021), RoFormer, https://arxiv.org/abs/2104.09864
 *  @see datamunge_nn_rotary_tables()
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_rotary_frequencies(
    int64_t                   width,
    double                    base,
    datamunge_nn_RotaryLayout layout,
    double*                   output);

/** @brief Fill cosine and sine tables for contiguous rotary positions.
 *  @param rows Number of positions, which can be zero.
 *  @param width Even number of features, at least two.
 *  @param base Finite positive frequency base.
 *  @param offset Nonnegative first position.
 *  @param layout Pair arrangement from datamunge_nn_RotaryLayout.
 *  @param cosine Caller-owned cosine table of rows times width doubles, nullable when empty.
 *  @param sine Separate caller-owned sine table of the same size, nullable when empty.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  double cosine[2], sine[2];
 *  datamunge_nn_rotary_tables(1, 2, 10000, 0, DATAMUNGE_NN_ROTARY_HALF_SPLIT, cosine, sine);
 *  // The cosine row is {1, 1} and the sine row is {0, 0}.
 *  @endcode
 *  @see datamunge_nn_rotary_frequencies()
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_rotary_tables(
    int64_t                   rows,
    int64_t                   width,
    double                    base,
    int64_t                   offset,
    datamunge_nn_RotaryLayout layout,
    double*                   cosine,
    double*                   sine);

/** @brief Fill the geometric ALiBi slope sequence, including non-power-of-two head counts.
 *  @param heads Positive number of attention heads.
 *  @param output Caller-owned buffer of heads doubles.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  double slopes[3];
 *  datamunge_nn_alibi_slopes(3, slopes);
 *  // The slopes are {0.0625, 0.00390625, 0.25}.
 *  @endcode
 *  @par References
 *  - Press et al. (2022), Train Short, Test Long, https://arxiv.org/abs/2108.12409
 *  @see datamunge_nn_alibi_bias()
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_alibi_slopes(int64_t heads, double* output);

/** @brief Fill row-major linear attention biases aligned to the bottom right.
 *  @param heads Positive number of attention heads.
 *  @param queries Nonnegative query count.
 *  @param keys Nonnegative key count.
 *  @param causal Use -1e9 for keys beyond the aligned query position.
 *  @param output Caller-owned [heads, queries, keys] buffer of doubles, nullable when empty.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  double bias[2];
 *  datamunge_nn_alibi_bias(1, 1, 2, true, bias);
 *  // The aligned query has biases {-0.00390625, 0} for keys zero and one.
 *  @endcode
 *  @see datamunge_nn_alibi_slopes()
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_alibi_bias(int64_t heads, int64_t queries, int64_t keys, bool causal, double* output);

/** @brief Fill T5 relative-position buckets, aligned to the bottom right.
 *  @param queries Nonnegative query count.
 *  @param keys Nonnegative key count.
 *  @param bidirectional Split past and future buckets evenly. Otherwise future keys use bucket
 * zero.
 *  @param buckets At least four buckets, and even when bidirectional.
 *  @param max_distance Saturation distance, strictly greater than the exact range.
 *  @param output Caller-owned [queries, keys] row-major buffer of int64_t, nullable when empty.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t buckets[2];
 *  datamunge_nn_relative_position_buckets(1, 2, true, 32, 128, buckets);
 *  // The buckets are {1, 0}.
 *  @endcode
 *  @par References
 *  - Raffel et al. (2020), Exploring the Limits of Transfer Learning with a Unified
 *    Text-to-Text Transformer, https://www.jmlr.org/papers/v21/20-074.html
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_relative_position_buckets(
    int64_t  queries,
    int64_t  keys,
    bool     bidirectional,
    int64_t  buckets,
    int64_t  max_distance,
    int64_t* output);

DATAMUNGE_C_END
#endif
