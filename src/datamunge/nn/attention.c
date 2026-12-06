/** @file attention.c
 *  @brief Native tiled attention, validation and CPU workspace scheduling. */

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/nn/parallel.h>
#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "attention_impl.h"
#include "conv_impl.h"
#include "parallel_impl.h"
#include "positional_variants_impl.h"
#include "shape_impl.h"

/** @brief Query/key tiles and the score threshold used by automatic dispatch. */
enum {
  ATTENTION_QUERY_BLOCK      = 64,     /**< Query rows in a tile. */
  ATTENTION_KEY_BLOCK        = 128,    /**< Key rows in a tile. */
  ATTENTION_AUTOMATIC_SCORES = 32 * 32 /**< Scores per head required by auto. */
};

datamunge_status datamunge_nn_attention_parameters(
    datamunge_nn_ShapeSpan q,
    datamunge_nn_ShapeSpan k,
    datamunge_nn_ShapeSpan v,
    double                 requested_scale,
    double*                scale) {
  if (q.rank < 2 || k.rank < 2 || v.rank < 2 || !q.dims || !k.dims || !v.dims)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "scaled_dot_product_attention: q, k and v need rank >= 2");
  const int64_t width = q.dims[q.rank - 1];
  if (width < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "scaled_dot_product_attention: key width must be positive");
  if (width != k.dims[k.rank - 1] || k.dims[k.rank - 2] != v.dims[v.rank - 2]) {
    datamunge_text_buffer message = {0};
    datamunge_text_append(&message, datamunge_text_of("scaled_dot_product_attention: shapes "));
    datamunge_nn_shape_append_text(&message, q);
    datamunge_text_append(&message, datamunge_text_of(", "));
    datamunge_nn_shape_append_text(&message, k);
    datamunge_text_append(&message, datamunge_text_of(", "));
    datamunge_nn_shape_append_text(&message, v);
    datamunge_text_append(
        &message, datamunge_text_of(" do not fit q [..., Tq, d], k [..., Tk, d], v [..., Tk, dv]"));
    return datamunge_nn_shape_message(&message);
  }
  *scale = requested_scale > 0 ? requested_scale : 1.0 / sqrt((double)width);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_attention_dropout(double rate) {
  if (!(rate >= 0 && rate < 1))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "scaled_dot_product_attention: dropout must be in [0, 1)");
  return DATAMUNGE_OK;
}

bool datamunge_nn_attention_auto_fuse(
    int64_t queries,
    int64_t keys,
    bool    weights,
    double  dropout,
    bool    bias_gradient) {
  return !weights && !(dropout > 0) && !bias_gradient && queries > 0 && keys > 0 &&
         queries >= 1 + (ATTENTION_AUTOMATIC_SCORES - 1) / keys;
}

datamunge_status datamunge_nn_attention_use_fused(
    int     mode,
    int64_t queries,
    int64_t keys,
    bool    weights,
    double  dropout,
    bool    bias_gradient,
    bool*   fused) {
  if (mode == DATAMUNGE_NN_ATTENTION_FUSED) {
    if (weights)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "scaled_dot_product_attention: the fused path returns no weights");
    if (dropout > 0)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "scaled_dot_product_attention: the fused path has no dropout");
    *fused = true;
  } else {
    *fused = mode != DATAMUNGE_NN_ATTENTION_PLAIN &&
             datamunge_nn_attention_auto_fuse(queries, keys, weights, dropout, bias_gradient);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_attention_batch_offsets(
    datamunge_nn_ShapeSpan lead,
    const int64_t*         strides,
    int64_t                offset,
    int64_t*               output) {
  int64_t batches = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(lead.dims, lead.rank, &batches));
  if (!batches)
    return DATAMUNGE_OK;
  if (!output || (lead.rank && !strides))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention: invalid mask layout");
  int64_t lowest = offset, highest = offset;
  bool    shared = true;
  for (size_t axis = 0; axis < lead.rank; ++axis) {
    int64_t span;
    if (!conv_mul_i64(strides[axis], lead.dims[axis] - 1, &span) ||
        (span < 0 ? !conv_add_i64(lowest, span, &lowest) : !conv_add_i64(highest, span, &highest)))
      return datamunge_error(DATAMUNGE_OVERFLOW, "attention: mask offset overflow");
    shared = shared && span == 0;
  }
  if (lowest < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention: negative mask storage offset");
  if (shared) {
    for (int64_t b = 0; b < batches; ++b)
      output[b] = offset;
    return DATAMUNGE_OK;
  }
  for (int64_t b = 0; b < batches; ++b) {
    int64_t rem = b, index = offset;
    for (size_t axis = lead.rank; axis > 0; --axis) {
      const int64_t dim = lead.dims[axis - 1];
      index += (rem % dim) * strides[axis - 1];
      rem /= dim;
    }
    output[b] = index;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_attention_mask_shape(
    datamunge_nn_ShapeSpan mask,
    datamunge_nn_ShapeSpan scores,
    const char*            operation) {
  bool compatible = mask.rank <= scores.rank;
  for (size_t axis = 0; compatible && axis < mask.rank; ++axis) {
    const int64_t dim = mask.dims[axis];
    compatible        = dim == 1 || dim == scores.dims[scores.rank - mask.rank + axis];
  }
  if (compatible)
    return DATAMUNGE_OK;
  datamunge_text_buffer message = {0};
  datamunge_text_append(&message, datamunge_text_of(operation));
  datamunge_text_append(&message, datamunge_text_of(": mask "));
  datamunge_nn_shape_append_text(&message, mask);
  datamunge_text_append(&message, datamunge_text_of(" does not broadcast to "));
  datamunge_nn_shape_append_text(&message, scores);
  return datamunge_nn_shape_message(&message);
}

datamunge_status datamunge_nn_attention_mask_extent(int64_t extent, bool first, int64_t* resolved) {
  const int64_t zero      = 0;
  const int64_t request[] = {first ? extent : 1, first ? 1 : extent};
  int64_t       shape[2];
  DATAMUNGE_TRY(datamunge_nn_shape_resolve_reshape(
      (datamunge_nn_ShapeSpan){&zero, 1}, (datamunge_nn_ShapeSpan){request, 2}, shape));
  *resolved = shape[first ? 0 : 1];
  return DATAMUNGE_OK;
}

/** @brief Combine explicit and causal keep masks and return the slot to read. */
static datamunge_status attention_keep(
    const datamunge_nn_AttentionBackend* backend,
    bool                                 has_keep,
    bool                                 causal,
    datamunge_nn_AttentionSlot*          keep) {
  *keep = DATAMUNGE_NN_ATTN_KEEP;
  if (causal) {
    *keep = DATAMUNGE_NN_ATTN_MASK;
    DATAMUNGE_TRY(backend->apply(
        backend->user,
        DATAMUNGE_NN_ATTN_CAUSAL_MASK,
        DATAMUNGE_NN_ATTN_MASK,
        DATAMUNGE_NN_ATTN_Q,
        DATAMUNGE_NN_ATTN_K,
        0));
    if (has_keep)
      DATAMUNGE_TRY(backend->apply(
          backend->user,
          DATAMUNGE_NN_ATTN_AND,
          DATAMUNGE_NN_ATTN_MASK,
          DATAMUNGE_NN_ATTN_KEEP,
          DATAMUNGE_NN_ATTN_MASK,
          0));
  }
  return DATAMUNGE_OK;
}

/** @brief Normalize scores, zeroing rows that have no visible key. */
static datamunge_status attention_softmax(
    const datamunge_nn_AttentionBackend* backend,
    bool                                 has_bias,
    bool                                 has_keep,
    datamunge_nn_AttentionSlot           keep) {
  datamunge_nn_AttentionApply apply = backend->apply;
  void*                       user  = backend->user;
  if (has_bias)
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_ADD,
        DATAMUNGE_NN_ATTN_WEIGHTS,
        DATAMUNGE_NN_ATTN_WEIGHTS,
        DATAMUNGE_NN_ATTN_BIAS,
        0));
  // A finite sentinel makes the softmax of a fully masked row finite before zeroing it.
  if (has_keep)
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_EXCLUDE,
        DATAMUNGE_NN_ATTN_WEIGHTS,
        DATAMUNGE_NN_ATTN_WEIGHTS,
        keep,
        -1e30));
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_SOFTMAX,
      DATAMUNGE_NN_ATTN_WEIGHTS,
      DATAMUNGE_NN_ATTN_WEIGHTS,
      DATAMUNGE_NN_ATTN_WEIGHTS,
      0));
  if (has_keep) {
    DATAMUNGE_TRY(apply(user, DATAMUNGE_NN_ATTN_ANY, DATAMUNGE_NN_ATTN_WORK, keep, keep, 0));
    bool all;
    DATAMUNGE_TRY(backend->all(user, DATAMUNGE_NN_ATTN_WORK, &all));
    if (!all)
      DATAMUNGE_TRY(apply(
          user,
          DATAMUNGE_NN_ATTN_KEEP_ROWS,
          DATAMUNGE_NN_ATTN_WEIGHTS,
          DATAMUNGE_NN_ATTN_WEIGHTS,
          DATAMUNGE_NN_ATTN_WORK,
          0));
  }
  return DATAMUNGE_OK;
}

/** @brief Require the primitive and optional scalar-predicate callbacks used by a formula. */
static datamunge_status attention_backend_check(
    const datamunge_nn_AttentionBackend* backend,
    bool                                 needs_all) {
  if (!backend || !backend->apply || (needs_all && !backend->all))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention: missing backend callback");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_attention_masked_softmax(
    const datamunge_nn_AttentionBackend* backend,
    bool                                 has_bias,
    bool                                 has_keep) {
  DATAMUNGE_TRY(attention_backend_check(backend, has_keep));
  return attention_softmax(backend, has_bias, has_keep, DATAMUNGE_NN_ATTN_KEEP);
}

/** @brief Materialize scaled scores and normalize them through the recorded softmax. */
static datamunge_status attention_weights(
    const datamunge_nn_AttentionBackend* backend,
    bool                                 has_bias,
    bool                                 has_keep,
    bool                                 causal,
    double                               scale) {
  datamunge_nn_AttentionSlot keep;
  DATAMUNGE_TRY(attention_keep(backend, has_keep, causal, &keep));
  DATAMUNGE_TRY(backend->apply(
      backend->user,
      DATAMUNGE_NN_ATTN_MATMUL_NT,
      DATAMUNGE_NN_ATTN_WEIGHTS,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_K,
      0));
  DATAMUNGE_TRY(backend->apply(
      backend->user,
      DATAMUNGE_NN_ATTN_SCALE,
      DATAMUNGE_NN_ATTN_WEIGHTS,
      DATAMUNGE_NN_ATTN_WEIGHTS,
      DATAMUNGE_NN_ATTN_WEIGHTS,
      scale));
  return attention_softmax(backend, has_bias, has_keep || causal, keep);
}

datamunge_status datamunge_nn_attention_plain_formula(
    const datamunge_nn_AttentionBackend* backend,
    bool                                 has_bias,
    bool                                 has_keep,
    bool                                 causal,
    double                               scale,
    double                               dropout) {
  DATAMUNGE_TRY(attention_backend_check(backend, has_keep || causal));
  DATAMUNGE_TRY(datamunge_nn_attention_dropout(dropout));
  DATAMUNGE_TRY(attention_weights(backend, has_bias, has_keep, causal, scale));
  datamunge_nn_AttentionSlot mix = DATAMUNGE_NN_ATTN_WEIGHTS;
  if (dropout > 0) {
    mix = DATAMUNGE_NN_ATTN_WORK;
    DATAMUNGE_TRY(backend->apply(
        backend->user,
        DATAMUNGE_NN_ATTN_DROPOUT,
        mix,
        DATAMUNGE_NN_ATTN_WEIGHTS,
        DATAMUNGE_NN_ATTN_WEIGHTS,
        dropout));
  }
  return backend->apply(
      backend->user, DATAMUNGE_NN_ATTN_MATMUL, DATAMUNGE_NN_ATTN_OUT, mix, DATAMUNGE_NN_ATTN_V, 0);
}

datamunge_status datamunge_nn_attention_backward_formula(
    const datamunge_nn_AttentionBackend* backend,
    bool                                 has_bias,
    bool                                 has_keep,
    bool                                 causal,
    double                               scale,
    bool                                 need_q,
    bool                                 need_k,
    bool                                 need_v,
    bool                                 need_bias) {
  DATAMUNGE_TRY(attention_backend_check(backend, has_keep || causal));
  if (need_bias && !has_bias)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention: bias gradient requires a bias");
  DATAMUNGE_TRY(attention_weights(backend, has_bias, has_keep, causal, scale));
  datamunge_nn_AttentionApply apply = backend->apply;
  void*                       user  = backend->user;
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_MATMUL_NT,
      DATAMUNGE_NN_ATTN_AUX,
      DATAMUNGE_NN_ATTN_GO,
      DATAMUNGE_NN_ATTN_V,
      0));
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_MUL,
      DATAMUNGE_NN_ATTN_WORK,
      DATAMUNGE_NN_ATTN_WEIGHTS,
      DATAMUNGE_NN_ATTN_AUX,
      0));
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_SUM_LAST,
      DATAMUNGE_NN_ATTN_WORK,
      DATAMUNGE_NN_ATTN_WORK,
      DATAMUNGE_NN_ATTN_WORK,
      0));
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_SUB,
      DATAMUNGE_NN_ATTN_WORK,
      DATAMUNGE_NN_ATTN_AUX,
      DATAMUNGE_NN_ATTN_WORK,
      0));
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_MUL,
      DATAMUNGE_NN_ATTN_WORK,
      DATAMUNGE_NN_ATTN_WEIGHTS,
      DATAMUNGE_NN_ATTN_WORK,
      0));
  if (need_q) {
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_MATMUL,
        DATAMUNGE_NN_ATTN_DQ,
        DATAMUNGE_NN_ATTN_WORK,
        DATAMUNGE_NN_ATTN_K,
        0));
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_SCALE,
        DATAMUNGE_NN_ATTN_DQ,
        DATAMUNGE_NN_ATTN_DQ,
        DATAMUNGE_NN_ATTN_DQ,
        scale));
  }
  if (need_k) {
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_MATMUL_TN,
        DATAMUNGE_NN_ATTN_DK,
        DATAMUNGE_NN_ATTN_WORK,
        DATAMUNGE_NN_ATTN_Q,
        0));
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_SCALE,
        DATAMUNGE_NN_ATTN_DK,
        DATAMUNGE_NN_ATTN_DK,
        DATAMUNGE_NN_ATTN_DK,
        scale));
  }
  if (need_v)
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_MATMUL_TN,
        DATAMUNGE_NN_ATTN_DV,
        DATAMUNGE_NN_ATTN_WEIGHTS,
        DATAMUNGE_NN_ATTN_GO,
        0));
  if (need_bias)
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_SUM_TO,
        DATAMUNGE_NN_ATTN_DB,
        DATAMUNGE_NN_ATTN_WORK,
        DATAMUNGE_NN_ATTN_BIAS,
        0));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_apply_rotary_rank(size_t rank) {
  if (rank < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "apply_rotary: x must be [..., T, d]");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_apply_rotary_formula(
    const datamunge_nn_AttentionBackend* backend,
    bool                                 half_split,
    bool                                 explicit_positions,
    bool                                 broadcast_heads) {
  DATAMUNGE_TRY(attention_backend_check(backend, false));
  datamunge_nn_AttentionApply apply = backend->apply;
  void*                       user  = backend->user;
  if (explicit_positions) {
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_DOUBLE,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_K,
        0));
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_EXPAND_LAST,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_K,
        0));
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_MUL,
        DATAMUNGE_NN_ATTN_WORK,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_V,
        0));
    if (broadcast_heads)
      DATAMUNGE_TRY(apply(
          user,
          DATAMUNGE_NN_ATTN_EXPAND_HEAD,
          DATAMUNGE_NN_ATTN_WORK,
          DATAMUNGE_NN_ATTN_WORK,
          DATAMUNGE_NN_ATTN_WORK,
          0));
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_COS,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_WORK,
        DATAMUNGE_NN_ATTN_WORK,
        0));
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_FLOATING,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_Q,
        0));
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_SIN,
        DATAMUNGE_NN_ATTN_V,
        DATAMUNGE_NN_ATTN_WORK,
        DATAMUNGE_NN_ATTN_WORK,
        0));
    DATAMUNGE_TRY(apply(
        user,
        DATAMUNGE_NN_ATTN_FLOATING,
        DATAMUNGE_NN_ATTN_V,
        DATAMUNGE_NN_ATTN_V,
        DATAMUNGE_NN_ATTN_Q,
        0));
  }
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_AS_FLOATING,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_Q,
      0));
  DATAMUNGE_TRY(apply(
      user,
      half_split ? DATAMUNGE_NN_ATTN_ROTATE_HALF : DATAMUNGE_NN_ATTN_ROTATE_PAIR,
      DATAMUNGE_NN_ATTN_AUX,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_Q,
      0));
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_MUL,
      DATAMUNGE_NN_ATTN_WORK,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_K,
      0));
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_MUL,
      DATAMUNGE_NN_ATTN_AUX,
      DATAMUNGE_NN_ATTN_AUX,
      DATAMUNGE_NN_ATTN_V,
      0));
  return apply(
      user,
      DATAMUNGE_NN_ATTN_ADD,
      DATAMUNGE_NN_ATTN_OUT,
      DATAMUNGE_NN_ATTN_WORK,
      DATAMUNGE_NN_ATTN_AUX,
      0);
}

datamunge_status datamunge_nn_additive_mask_formula(
    const datamunge_nn_AttentionBackend* backend,
    double                               value) {
  DATAMUNGE_TRY(attention_backend_check(backend, false));
  DATAMUNGE_TRY(backend->apply(
      backend->user,
      DATAMUNGE_NN_ATTN_KEEP_INPUT,
      DATAMUNGE_NN_ATTN_KEEP,
      DATAMUNGE_NN_ATTN_KEEP,
      DATAMUNGE_NN_ATTN_KEEP,
      0));
  return backend->apply(
      backend->user,
      DATAMUNGE_NN_ATTN_ADDITIVE_SELECT,
      DATAMUNGE_NN_ATTN_OUT,
      DATAMUNGE_NN_ATTN_KEEP,
      DATAMUNGE_NN_ATTN_KEEP,
      value);
}

datamunge_status datamunge_nn_token_mask_plan(
    datamunge_nn_ShapeSpan input,
    int64_t                pad_id,
    int64_t                shape[4],
    double*                compare) {
  if (input.rank != 2 || !input.dims || !shape || !compare || input.dims[0] < 0 ||
      input.dims[1] < 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "padding_keep_mask_from_ids: ids must be [N, T]");
  shape[0] = input.dims[0];
  shape[1] = shape[2] = 1;
  shape[3]            = input.dims[1];
  *compare            = (double)pad_id;
  return DATAMUNGE_OK;
}

/** @brief Check the rank and dimensions of a key or value buffer. */
static bool kv_layout_valid(datamunge_nn_AttentionLayout layout) {
  return layout.shape.rank == 4 && layout.shape.dims && datamunge_nn_dtype_size(layout.dtype) &&
         layout.shape.dims[0] >= 0 && layout.shape.dims[1] >= 0 && layout.shape.dims[2] >= 0 &&
         layout.shape.dims[3] >= 0;
}

datamunge_status datamunge_nn_kv_cache_plan(
    datamunge_nn_AttentionLayout     keys,
    datamunge_nn_AttentionLayout     values,
    const datamunge_nn_KvCacheState* state,
    bool                             record,
    datamunge_nn_KvCachePlan*        plan) {
  if (!kv_layout_valid(keys) || !kv_layout_valid(values) ||
      keys.shape.dims[2] != values.shape.dims[2])
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "KvCache::append: keys and values must be [N, heads, t, dh] with the same t");
  if (!plan)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KvCache::append: missing output plan");
  const int64_t old_length = state ? state->length : 0;
  const bool    buffered   = state && state->buffered;
  if (old_length < 0 ||
      ((old_length || buffered) &&
       (!kv_layout_valid(state->keys) || !kv_layout_valid(state->values) ||
        state->keys.shape.dims[2] < old_length || state->values.shape.dims[2] < old_length)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KvCache::append: invalid cache state");
  if (old_length > 0) {
    const int64_t* k      = keys.shape.dims;
    const int64_t* v      = values.shape.dims;
    const int64_t* cached = state->keys.shape.dims;
    if (cached[0] != k[0] || cached[1] != k[1] || cached[3] != k[3] ||
        state->values.shape.dims[3] != v[3] || state->keys.dtype != keys.dtype ||
        state->values.dtype != values.dtype) {
      const int64_t         visible[] = {cached[0], cached[1], old_length, cached[3]};
      datamunge_text_buffer message   = {0};
      datamunge_text_append(&message, datamunge_text_of("KvCache::append: new keys/values "));
      datamunge_nn_shape_append_text(&message, keys.shape);
      datamunge_text_append(&message, datamunge_text_of(" do not match the cache "));
      datamunge_nn_shape_append_text(&message, (datamunge_nn_ShapeSpan){visible, 4});
      return datamunge_nn_shape_message(&message);
    }
  }
  int64_t length;
  if (!conv_add_i64(old_length, keys.shape.dims[2], &length))
    return datamunge_error(DATAMUNGE_OVERFLOW, "KvCache::append: length overflow");
  const int64_t capacity = buffered ? state->keys.shape.dims[2] : 0;
  if (record) {
    *plan = (datamunge_nn_KvCachePlan){
        old_length ? DATAMUNGE_NN_KV_CONCAT : DATAMUNGE_NN_KV_REPLACE, length, length};
  } else if (buffered && capacity >= length) {
    *plan = (datamunge_nn_KvCachePlan){DATAMUNGE_NN_KV_WRITE, length, capacity};
  } else {
    const int64_t doubled = capacity <= INT64_MAX / 2 ? capacity * 2 : INT64_MAX;
    const int64_t grown   = doubled < 16 ? 16 : doubled;
    *plan =
        (datamunge_nn_KvCachePlan){DATAMUNGE_NN_KV_GROW, length, length > grown ? length : grown};
  }
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_split_heads_shape(datamunge_nn_ShapeSpan input, int64_t heads, int64_t output[4]) {
  const int64_t* dims = input.dims;
  if ((input.rank && !dims) || !output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "split_heads: missing shape buffers");
  if (input.rank != 3 || heads < 1 || dims[0] < 0 || dims[1] < 0 || dims[2] < 0 ||
      dims[2] % heads) {
    datamunge_text_buffer message = {0};
    datamunge_text_append(
        &message, datamunge_text_of("split_heads: expected [N, T, heads * dh], got "));
    datamunge_nn_shape_append_text(&message, input);
    return datamunge_nn_shape_message(&message);
  }
  output[0] = dims[0];
  output[1] = dims[1];
  output[2] = heads;
  output[3] = dims[2] / heads;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_merge_heads_shape(datamunge_nn_ShapeSpan input, int64_t output[3]) {
  if (input.rank != 4 || !input.dims || !output || input.dims[0] < 0 || input.dims[1] < 0 ||
      input.dims[2] < 0 || input.dims[3] < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "merge_heads: expected [N, heads, T, dh]");
  const int64_t* dims = input.dims;
  if (!conv_mul_i64(dims[1], dims[3], &output[2]))
    return datamunge_error(DATAMUNGE_OVERFLOW, "merge_heads: feature width overflow");
  output[0] = dims[0];
  output[1] = dims[2];
  return DATAMUNGE_OK;
}

/** @brief Dispatch a learned layer primitive with slot operands and an optional index. */
static datamunge_status layer_step(
    const datamunge_nn_AttentionLayerBackend* backend,
    datamunge_nn_AttentionLayerOp             op,
    datamunge_nn_AttentionSlot                dest,
    datamunge_nn_AttentionSlot                a,
    datamunge_nn_AttentionSlot                b,
    int64_t                                   index) {
  return backend->apply(
      backend->math.user,
      &(datamunge_nn_AttentionLayerStep){.op = op, .dest = dest, .a = a, .b = b, .index = index});
}

/** @brief Reshape a live slot using the dimensions supplied by the C formula. */
static datamunge_status layer_reshape(
    const datamunge_nn_AttentionLayerBackend* backend,
    datamunge_nn_AttentionSlot                slot,
    const int64_t*                            dims,
    size_t                                    rank) {
  return backend->apply(
      backend->math.user,
      &(datamunge_nn_AttentionLayerStep){
          .op = DATAMUNGE_NN_ATTN_LAYER_RESHAPE, .dest = slot, .a = slot, .shape = {dims, rank}});
}

/** @brief Retrieve a C-selected parameter and initializer from the supplied store. */
static datamunge_status layer_parameter(
    const datamunge_nn_AttentionLayerBackend* backend,
    datamunge_nn_AttentionSlot                slot,
    const char*                               suffix,
    const int64_t*                            dims,
    size_t                                    rank,
    datamunge_nn_AttentionLayerInit           init,
    double                                    number) {
  return backend->apply(
      backend->math.user,
      &(datamunge_nn_AttentionLayerStep){.op     = DATAMUNGE_NN_ATTN_LAYER_PARAMETER,
                                         .dest   = slot,
                                         .shape  = {dims, rank},
                                         .suffix = suffix,
                                         .index  = init,
                                         .number = number});
}

/** @brief Read the input rank in the same order as the Tensor wrapper. */
static datamunge_status layer_rank(datamunge_nn_ShapeSpan input, size_t rank, const char* message) {
  if (input.rank == SIZE_MAX)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Tensor: use of an undefined tensor");
  if (input.rank != rank || !input.dims)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
  for (size_t axis = 0; axis < rank; ++axis)
    if (input.dims[axis] < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
  return DATAMUNGE_OK;
}

/** @brief Project the last axis with a learned matrix and optional bias. */
static datamunge_status layer_project(
    const datamunge_nn_AttentionLayerBackend* backend,
    datamunge_nn_AttentionSlot                input,
    const int64_t*                            shape,
    int64_t                                   width,
    const char*                               weight,
    const char*                               bias,
    bool                                      use_bias) {
  const int64_t rows[]   = {-1, shape[2]};
  const int64_t matrix[] = {shape[2], width};
  const int64_t result[] = {shape[0], shape[1], width};
  DATAMUNGE_TRY(layer_parameter(
      backend, DATAMUNGE_NN_ATTN_AUX, weight, matrix, 2, DATAMUNGE_NN_ATTN_LAYER_PROJECTION, 0));
  DATAMUNGE_TRY(layer_reshape(backend, input, rows, 2));
  DATAMUNGE_TRY(backend->math.apply(
      backend->math.user, DATAMUNGE_NN_ATTN_MATMUL, input, input, DATAMUNGE_NN_ATTN_AUX, 0));
  DATAMUNGE_TRY(layer_reshape(backend, input, result, 3));
  if (use_bias) {
    DATAMUNGE_TRY(layer_parameter(
        backend, DATAMUNGE_NN_ATTN_AUX, bias, &width, 1, DATAMUNGE_NN_ATTN_LAYER_ZEROS, 0));
    DATAMUNGE_TRY(layer_step(
        backend, DATAMUNGE_NN_ATTN_LAYER_BIAS_ADD, input, input, DATAMUNGE_NN_ATTN_AUX, 0));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_multi_head_formula(
    const datamunge_nn_AttentionLayerBackend* backend,
    datamunge_nn_ShapeSpan                    q,
    datamunge_nn_ShapeSpan                    k,
    datamunge_nn_ShapeSpan                    v,
    datamunge_nn_AttentionLayerOptions        options) {
  if (!backend || !backend->apply || !backend->shape ||
      (options.cache && options.rotary && !backend->cache_length))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention: missing layer callback");
  DATAMUNGE_TRY(attention_backend_check(&backend->math, false));
  const char* input_error = "multi_head_attention: inputs must be [N, T, features]";
  DATAMUNGE_TRY(layer_rank(q, 3, input_error));
  DATAMUNGE_TRY(layer_rank(k, 3, input_error));
  DATAMUNGE_TRY(layer_rank(v, 3, input_error));
  const int64_t width = q.dims[2], heads = options.heads;
  if (width < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "multi_head_attention: d_model (the query feature size) must be positive");
  if (heads < 1 || width % heads)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "multi_head_attention: d_model %" PRId64 " is not divisible by heads %" PRId64,
        width,
        heads);
  const int64_t kv_heads = options.kv_heads > 0 ? options.kv_heads : heads;
  if (heads % kv_heads)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "multi_head_attention: heads must be a multiple of kv_heads");
  const int64_t kv_width = kv_heads * (width / heads);
  DATAMUNGE_TRY(
      layer_project(backend, DATAMUNGE_NN_ATTN_Q, q.dims, width, "/Wq", "/bq", options.bias));
  DATAMUNGE_TRY(layer_step(
      backend,
      DATAMUNGE_NN_ATTN_LAYER_SPLIT,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_Q,
      heads));
  DATAMUNGE_TRY(
      layer_project(backend, DATAMUNGE_NN_ATTN_K, k.dims, kv_width, "/Wk", "/bk", options.bias));
  DATAMUNGE_TRY(layer_step(
      backend,
      DATAMUNGE_NN_ATTN_LAYER_SPLIT,
      DATAMUNGE_NN_ATTN_K,
      DATAMUNGE_NN_ATTN_K,
      DATAMUNGE_NN_ATTN_K,
      kv_heads));
  DATAMUNGE_TRY(
      layer_project(backend, DATAMUNGE_NN_ATTN_V, v.dims, kv_width, "/Wv", "/bv", options.bias));
  DATAMUNGE_TRY(layer_step(
      backend,
      DATAMUNGE_NN_ATTN_LAYER_SPLIT,
      DATAMUNGE_NN_ATTN_V,
      DATAMUNGE_NN_ATTN_V,
      DATAMUNGE_NN_ATTN_V,
      kv_heads));
  if (options.rotary) {
    const int64_t offset = options.cache ? backend->cache_length(backend->math.user) : 0;
    DATAMUNGE_TRY(layer_step(
        backend,
        DATAMUNGE_NN_ATTN_LAYER_ROTATE,
        DATAMUNGE_NN_ATTN_Q,
        DATAMUNGE_NN_ATTN_Q,
        DATAMUNGE_NN_ATTN_Q,
        offset));
    DATAMUNGE_TRY(layer_step(
        backend,
        DATAMUNGE_NN_ATTN_LAYER_ROTATE,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_K,
        offset));
  }
  if (options.cache)
    DATAMUNGE_TRY(layer_step(
        backend,
        DATAMUNGE_NN_ATTN_LAYER_APPEND,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_V,
        0));
  if (kv_heads != heads) {
    const int64_t groups = heads / kv_heads;
    DATAMUNGE_TRY(layer_step(
        backend,
        DATAMUNGE_NN_ATTN_LAYER_REPEAT,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_K,
        DATAMUNGE_NN_ATTN_K,
        groups));
    DATAMUNGE_TRY(layer_step(
        backend,
        DATAMUNGE_NN_ATTN_LAYER_REPEAT,
        DATAMUNGE_NN_ATTN_V,
        DATAMUNGE_NN_ATTN_V,
        DATAMUNGE_NN_ATTN_V,
        groups));
  }
  DATAMUNGE_TRY(backend->apply(
      backend->math.user,
      &(datamunge_nn_AttentionLayerStep){.op     = DATAMUNGE_NN_ATTN_LAYER_ATTEND,
                                         .dest   = DATAMUNGE_NN_ATTN_OUT,
                                         .number = options.training ? options.dropout : 0.0}));
  DATAMUNGE_TRY(layer_step(
      backend,
      DATAMUNGE_NN_ATTN_LAYER_MERGE,
      DATAMUNGE_NN_ATTN_OUT,
      DATAMUNGE_NN_ATTN_OUT,
      DATAMUNGE_NN_ATTN_OUT,
      0));
  const datamunge_nn_ShapeSpan output = backend->shape(backend->math.user, DATAMUNGE_NN_ATTN_OUT);
  DATAMUNGE_TRY(layer_rank(output, 3, "attention: expected a merged [N, T, features] result"));
  return layer_project(
      backend, DATAMUNGE_NN_ATTN_OUT, output.dims, width, "/Wo", "/bo", options.bias);
}

datamunge_status datamunge_nn_additive_attention_formula(
    const datamunge_nn_AttentionLayerBackend* backend,
    datamunge_nn_ShapeSpan                    q,
    datamunge_nn_ShapeSpan                    k,
    datamunge_nn_ShapeSpan                    v,
    int64_t                                   units,
    int                                       mask_dtype) {
  if (!backend || !backend->apply)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention: missing layer callback");
  DATAMUNGE_TRY(attention_backend_check(
      &backend->math, mask_dtype >= 0 && !datamunge_nn_dtype_is_floating(mask_dtype)));
  const char* input_error = "additive_attention: expected q [N, dq], k [N, T, dk], v [N, T, dv]";
  DATAMUNGE_TRY(layer_rank(q, 2, input_error));
  DATAMUNGE_TRY(layer_rank(k, 3, input_error));
  DATAMUNGE_TRY(layer_rank(v, 3, input_error));
  const int64_t n = k.dims[0], t = k.dims[1], dq = q.dims[1], dk = k.dims[2], dv = v.dims[2];
  if (n != q.dims[0] || v.dims[1] != t)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", input_error);
  DATAMUNGE_TRY(layer_parameter(
      backend,
      DATAMUNGE_NN_ATTN_AUX,
      "/Wq",
      (int64_t[]){dq, units},
      2,
      DATAMUNGE_NN_ATTN_LAYER_GLOROT,
      0));
  DATAMUNGE_TRY(layer_parameter(
      backend,
      DATAMUNGE_NN_ATTN_WORK,
      "/Wk",
      (int64_t[]){dk, units},
      2,
      DATAMUNGE_NN_ATTN_LAYER_GLOROT,
      0));
  DATAMUNGE_TRY(layer_parameter(
      backend,
      DATAMUNGE_NN_ATTN_MASK,
      "/v",
      (int64_t[]){units, 1},
      2,
      DATAMUNGE_NN_ATTN_LAYER_GLOROT,
      0));
  datamunge_nn_AttentionApply apply = backend->math.apply;
  void*                       user  = backend->math.user;
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_MATMUL,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_AUX,
      0));
  DATAMUNGE_TRY(layer_step(
      backend,
      DATAMUNGE_NN_ATTN_LAYER_EXPAND,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_Q,
      1));
  DATAMUNGE_TRY(layer_reshape(backend, DATAMUNGE_NN_ATTN_K, (int64_t[]){-1, dk}, 2));
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_MATMUL,
      DATAMUNGE_NN_ATTN_K,
      DATAMUNGE_NN_ATTN_K,
      DATAMUNGE_NN_ATTN_WORK,
      0));
  DATAMUNGE_TRY(layer_reshape(backend, DATAMUNGE_NN_ATTN_K, (int64_t[]){n, t, units}, 3));
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_ADD,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_K,
      0));
  DATAMUNGE_TRY(layer_step(
      backend,
      DATAMUNGE_NN_ATTN_LAYER_TANH,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_Q,
      0));
  DATAMUNGE_TRY(layer_reshape(backend, DATAMUNGE_NN_ATTN_Q, (int64_t[]){-1, units}, 2));
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_MATMUL,
      DATAMUNGE_NN_ATTN_WEIGHTS,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_MASK,
      0));
  DATAMUNGE_TRY(layer_reshape(backend, DATAMUNGE_NN_ATTN_WEIGHTS, (int64_t[]){n, t}, 2));
  const bool additive = datamunge_nn_dtype_is_floating(mask_dtype);
  const bool keep     = mask_dtype >= 0 && !additive;
  if (keep || additive)
    DATAMUNGE_TRY(layer_step(
        backend,
        DATAMUNGE_NN_ATTN_LAYER_MASK,
        additive ? DATAMUNGE_NN_ATTN_BIAS : DATAMUNGE_NN_ATTN_KEEP,
        DATAMUNGE_NN_ATTN_KEEP,
        DATAMUNGE_NN_ATTN_WEIGHTS,
        additive));
  DATAMUNGE_TRY(datamunge_nn_attention_masked_softmax(&backend->math, additive, keep));
  DATAMUNGE_TRY(layer_step(
      backend,
      DATAMUNGE_NN_ATTN_LAYER_EXPAND,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_WEIGHTS,
      DATAMUNGE_NN_ATTN_WEIGHTS,
      1));
  DATAMUNGE_TRY(apply(
      user,
      DATAMUNGE_NN_ATTN_MATMUL,
      DATAMUNGE_NN_ATTN_OUT,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_V,
      0));
  return layer_reshape(backend, DATAMUNGE_NN_ATTN_OUT, (int64_t[]){n, dv}, 2);
}

datamunge_status datamunge_nn_learned_position_formula(
    const datamunge_nn_AttentionLayerBackend* backend,
    int64_t                                   length,
    int64_t                                   width,
    double                                    stddev) {
  if (!backend || !backend->apply)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention: missing layer callback");
  return layer_parameter(
      backend,
      DATAMUNGE_NN_ATTN_OUT,
      "/pos",
      (int64_t[]){length, width},
      2,
      DATAMUNGE_NN_ATTN_LAYER_NORMAL,
      stddev);
}

datamunge_status datamunge_nn_relative_bias_formula(
    const datamunge_nn_AttentionLayerBackend* backend,
    int64_t                                   queries,
    int64_t                                   keys,
    int64_t                                   buckets,
    int64_t                                   heads,
    bool                                      bidirectional,
    int64_t                                   max_distance) {
  if (!backend || !backend->apply)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention: missing layer callback");
  DATAMUNGE_TRY(layer_parameter(
      backend,
      DATAMUNGE_NN_ATTN_Q,
      "/rel_bias",
      (int64_t[]){buckets, heads},
      2,
      DATAMUNGE_NN_ATTN_LAYER_ZEROS,
      0));
  DATAMUNGE_TRY(
      datamunge_nn_relative_position_check(queries, keys, bidirectional, buckets, max_distance));
  const int64_t bounds[] = {queries, keys, buckets, max_distance};
  DATAMUNGE_TRY(backend->apply(
      backend->math.user,
      &(datamunge_nn_AttentionLayerStep){.op    = DATAMUNGE_NN_ATTN_LAYER_BUCKETS,
                                         .dest  = DATAMUNGE_NN_ATTN_K,
                                         .shape = {bounds, 4},
                                         .index = bidirectional}));
  DATAMUNGE_TRY(layer_step(
      backend,
      DATAMUNGE_NN_ATTN_LAYER_GATHER,
      DATAMUNGE_NN_ATTN_OUT,
      DATAMUNGE_NN_ATTN_Q,
      DATAMUNGE_NN_ATTN_K,
      0));
  return layer_step(
      backend,
      DATAMUNGE_NN_ATTN_LAYER_HEADS_FIRST,
      DATAMUNGE_NN_ATTN_OUT,
      DATAMUNGE_NN_ATTN_OUT,
      DATAMUNGE_NN_ATTN_OUT,
      0);
}

/** @brief Attention operands and checked working extents. */
typedef struct AttentionJob {
  const datamunge_nn_AttentionProblem* problem;         /**< Shared read-only problem. */
  const datamunge_nn_BlasMemory*       memory;          /**< Optional cached GEMM panels. */
  size_t                               width;           /**< Bytes per floating scalar. */
  int64_t                              q_elements;      /**< Number of query elements. */
  int64_t                              k_elements;      /**< Number of key elements. */
  int64_t                              v_elements;      /**< Number of value elements. */
  int64_t                              output_elements; /**< Number of output elements. */
  int64_t                              rows;            /**< Query rows over all batches. */
  int64_t                              query_blocks;    /**< Query blocks per batch. */
  int64_t                              key_blocks;      /**< Key blocks per batch. */
  int64_t                              tile_rows;       /**< Maximum query rows in a tile. */
  int64_t                              scores;          /**< Maximum scores in a tile. */
  int64_t     forward_scratch; /**< Floating workspace per forward worker. */
  void*       output;          /**< Forward output destination. */
  void*       logsumexp;       /**< Forward log-sum-exp destination. */
  const void* saved_output;    /**< Forward values used by the adjoint. */
  const void* saved_lse;       /**< Forward log-sum-exp used by the adjoint. */
  const void* gradient;        /**< Incoming output gradient. */
  void*       dq;              /**< Query adjoint. */
  void*       dk;              /**< Key adjoint. */
  void*       dv;              /**< Value adjoint. */
  void*       delta;           /**< Temporary output/gradient dot product per row. */
} AttentionJob;

/** @brief Return the smaller of two tile extents. */
static inline int64_t attn_min(int64_t a, int64_t b) {
  return a < b ? a : b;
}

/** @brief Number of positive query or key tiles in an extent. */
static int64_t attn_blocks(int64_t extent, int64_t block) {
  return extent ? 1 + (extent - 1) / block : 0;
}

/** @brief Return the exclusive visible-key limit for a query block. */
static inline int64_t
attn_key_limit(const datamunge_nn_AttentionProblem* p, int64_t first, int64_t count) {
  if (!p->causal)
    return p->keys;
  const int64_t end = p->keys - (p->queries - first - count);
  return end > 0 ? end : 0;
}

/** @brief Allocate one scalar workspace after checking its byte count. */
static void* attn_alloc(int64_t elements, size_t width) {
  return datamunge_alloc((size_t)elements * width);
}

/** @brief Check counts used by dense buffers and the flattened query and key ranges. */
static datamunge_status attn_prepare(const datamunge_nn_AttentionProblem* p, AttentionJob* job) {
  if (!p || p->batches < 0 || p->queries < 0 || p->keys < 0 || p->key_width < 1 ||
      p->value_width < 0 || !datamunge_nn_dtype_is_floating(p->dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention: invalid packed problem");
  job->problem = p;
  job->width   = p->dtype == DATAMUNGE_NN_FLOAT32 ? sizeof(float) : sizeof(double);
  int64_t        key_rows;
  const uint64_t limit = SIZE_MAX / job->width;
  if (!conv_mul_i64(p->batches, p->queries, &job->rows) ||
      !conv_mul_i64(p->batches, p->keys, &key_rows) ||
      !conv_mul_i64(job->rows, p->key_width, &job->q_elements) ||
      !conv_mul_i64(key_rows, p->key_width, &job->k_elements) ||
      !conv_mul_i64(key_rows, p->value_width, &job->v_elements) ||
      !conv_mul_i64(job->rows, p->value_width, &job->output_elements) ||
      (uint64_t)job->q_elements > limit || (uint64_t)job->k_elements > limit ||
      (uint64_t)job->v_elements > limit || (uint64_t)job->output_elements > limit)
    return datamunge_error(DATAMUNGE_OVERFLOW, "attention: packed buffer size overflow");
  if ((job->q_elements && !p->query) || (job->k_elements && !p->key) ||
      (job->v_elements && !p->value))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention: missing input buffer");
  job->query_blocks = attn_blocks(p->queries, ATTENTION_QUERY_BLOCK);
  job->key_blocks   = attn_blocks(p->keys, ATTENTION_KEY_BLOCK);
  job->tile_rows    = attn_min(p->queries, ATTENTION_QUERY_BLOCK);
  job->scores       = job->tile_rows * attn_min(p->keys, ATTENTION_KEY_BLOCK);
  return DATAMUNGE_OK;
}

/** @brief Avoid a pool submission when the range fits one grain or runs inline. */
static datamunge_status
attn_schedule(int64_t count, int64_t grain, datamunge_nn_ParallelTask task, AttentionJob* job) {
  if (!count)
    return DATAMUNGE_OK;
  if (count <= grain || datamunge_nn_parallel_one_thread())
    return task(job, 0, count);
  return datamunge_nn_parallel_for(0, count, grain, task, job);
}

/** @brief Feed native GEMM work into the same persistent pool. */
static datamunge_status attn_gemm_submit(
    int64_t                count,
    int64_t                grain,
    datamunge_nn_BlasRange task,
    void*                  data,
    void*                  user) {
  (void)user;
  return datamunge_nn_parallel_for(0, count, grain, task, data);
}

/** @brief Read the configured worker count for large products. */
static datamunge_status attn_gemm_workers(int64_t* threads) {
  int count = 1;
  DATAMUNGE_TRY(datamunge_nn_get_num_threads(&count));
  *threads = count;
  return DATAMUNGE_OK;
}

/** @brief Executor passed into the typed GEMM drivers. */
static const datamunge_nn_BlasExecutor attn_executor = {attn_gemm_submit, NULL, 1};

/** @cond ATTENTION_INSTANTIATIONS */
#define AT_SUFFIX(name) name##_f32
#define AT_TYPE float
#define AT_EXP expf
#define AT_LOG logf
#define AT_GEMM datamunge_nn_sgemm_work
#include "attention_cpu.inc"
#undef AT_GEMM
#undef AT_LOG
#undef AT_EXP
#undef AT_TYPE
#undef AT_SUFFIX
#define AT_SUFFIX(name) name##_f64
#define AT_TYPE double
#define AT_EXP exp
#define AT_LOG log
#define AT_GEMM datamunge_nn_dgemm_work
#include "attention_cpu.inc"
#undef AT_GEMM
#undef AT_LOG
#undef AT_EXP
#undef AT_TYPE
#undef AT_SUFFIX
/** @endcond */

datamunge_status datamunge_nn_attention_forward_work(
    const datamunge_nn_AttentionProblem* problem,
    void*                                output,
    void*                                logsumexp,
    const datamunge_nn_BlasMemory*       memory) {
  AttentionJob job = {.memory = memory, .output = output, .logsumexp = logsumexp};
  DATAMUNGE_TRY(attn_prepare(problem, &job));
  if ((job.output_elements && !output) || (job.rows && !logsumexp))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention: missing forward destination");
  if (!job.rows)
    return DATAMUNGE_OK;
  if (!conv_mul_i64(job.tile_rows, problem->value_width, &job.forward_scratch) ||
      !conv_add_i64(job.forward_scratch, job.scores + 2 * job.tile_rows, &job.forward_scratch) ||
      (uint64_t)job.forward_scratch > SIZE_MAX / job.width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "attention: forward workspace overflow");
  return attn_schedule(
      problem->batches * job.query_blocks,
      1,
      job.width == sizeof(float) ? forward_tiles_f32 : forward_tiles_f64,
      &job);
}

datamunge_status datamunge_nn_attention_forward(
    const datamunge_nn_AttentionProblem* problem,
    void*                                output,
    void*                                logsumexp) {
  return datamunge_nn_attention_forward_work(problem, output, logsumexp, NULL);
}

datamunge_status datamunge_nn_attention_backward_work(
    const datamunge_nn_AttentionProblem* problem,
    const void*                          output,
    const void*                          logsumexp,
    const void*                          gradient,
    void*                                dq,
    void*                                dk,
    void*                                dv,
    const datamunge_nn_BlasMemory*       memory) {
  AttentionJob job = {
      .memory       = memory,
      .saved_output = output,
      .saved_lse    = logsumexp,
      .gradient     = gradient,
      .dq           = dq,
      .dk           = dk,
      .dv           = dv};
  DATAMUNGE_TRY(attn_prepare(problem, &job));
  if ((job.output_elements && (!output || !gradient)) || (job.rows && !logsumexp) ||
      (job.q_elements && !dq) || (job.k_elements && !dk) || (job.v_elements && !dv))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention: missing backward buffer");
  if (job.q_elements)
    memset(dq, 0, (size_t)job.q_elements * job.width);
  if (job.k_elements)
    memset(dk, 0, (size_t)job.k_elements * job.width);
  if (job.v_elements)
    memset(dv, 0, (size_t)job.v_elements * job.width);
  if (!job.rows || !job.key_blocks)
    return DATAMUNGE_OK;
  job.delta = attn_alloc(job.rows, job.width);
  if (!job.delta)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "attention: backward row workspace");
  const datamunge_status status =
      job.width == sizeof(float) ? backward_f32(&job) : backward_f64(&job);
  datamunge_free(job.delta);
  return status;
}

datamunge_status datamunge_nn_attention_backward(
    const datamunge_nn_AttentionProblem* problem,
    const void*                          output,
    const void*                          logsumexp,
    const void*                          gradient,
    void*                                dq,
    void*                                dk,
    void*                                dv) {
  return datamunge_nn_attention_backward_work(
      problem, output, logsumexp, gradient, dq, dk, dv, NULL);
}

/** @brief Check that the packed shape fits both a signed index and a byte count. */
static bool attention_table_fits(int64_t rows, int64_t width, size_t element_size) {
  int64_t count;
  return conv_mul_i64(rows, width, &count) && (uint64_t)count <= SIZE_MAX / element_size;
}

/** @brief Set a Boolean row to a kept prefix followed by an excluded suffix. */
static void attention_mask_row(bool* output, int64_t keys, int64_t prefix) {
  for (int64_t key = 0; key < prefix; ++key)
    output[key] = true;
  for (int64_t key = prefix; key < keys; ++key)
    output[key] = false;
}

datamunge_status datamunge_nn_causal_keep_mask(int64_t queries, int64_t keys, bool* output) {
  if (queries < 0 || keys < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal_keep_mask: negative length");
  if (!attention_table_fits(queries, keys, sizeof(bool)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "causal_keep_mask: table size overflow");
  if (!queries || !keys)
    return DATAMUNGE_OK;
  if (!output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal_keep_mask: missing output");
  for (int64_t i = 0; i < queries; ++i) {
    const int64_t prefix = keys - (queries - i - 1);
    attention_mask_row(output + i * keys, keys, prefix > 0 ? prefix : 0);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_padding_keep_mask(
    int64_t        batches,
    int64_t        keys,
    const int64_t* lengths,
    int64_t        stride,
    bool*          output) {
  if (batches < 0 || keys < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "padding_keep_mask: negative extent");
  int64_t last;
  if (!attention_table_fits(batches, keys, sizeof(bool)) ||
      (batches && !conv_mul_i64(stride, batches - 1, &last)))
    return datamunge_error(
        DATAMUNGE_OVERFLOW, "padding_keep_mask: table size or length stride overflow");
  if (!batches || !keys)
    return DATAMUNGE_OK;
  if (!lengths || !output)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "padding_keep_mask: missing input or output");
  for (int64_t batch = 0; batch < batches; ++batch) {
    const int64_t length = lengths[batch * stride];
    attention_mask_row(output + batch * keys, keys, length > 0 ? attn_min(length, keys) : 0);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_causal_padding_lengths(
    int64_t        batches,
    int64_t        tokens,
    const int64_t* lengths,
    int64_t        stride) {
  if (batches <= 0 || tokens <= 0 || !lengths)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "causal_padding_keep_mask: expected a nonempty CPU integer vector and positive T");
  int64_t last;
  if (!conv_mul_i64(stride, batches - 1, &last))
    return datamunge_error(DATAMUNGE_OVERFLOW, "causal_padding_keep_mask: length stride overflow");
  for (int64_t batch = 0; batch < batches; ++batch) {
    const int64_t length = lengths[batch * stride];
    if (length < 0 || length > tokens)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "causal_padding_keep_mask: length outside [0, T]");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_causal_padding_keep_mask(
    int64_t        batches,
    int64_t        tokens,
    const int64_t* lengths,
    int64_t        stride,
    bool*          output) {
  DATAMUNGE_TRY(datamunge_nn_causal_padding_lengths(batches, tokens, lengths, stride));
  int64_t rows;
  if (!conv_mul_i64(batches, tokens, &rows) || !attention_table_fits(rows, tokens, sizeof(bool)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "causal_padding_keep_mask: table size overflow");
  if (!output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal_padding_keep_mask: missing output");
  for (int64_t batch = 0; batch < batches; ++batch) {
    const int64_t length = lengths[batch * stride];
    for (int64_t i = 0; i < tokens; ++i) {
      attention_mask_row(output, tokens, i < length ? i + 1 : 0);
      output += tokens;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_sinusoidal_check(int64_t rows, int64_t width, double base, int64_t offset) {
  if (rows < 0 || width < 2 || width % 2 != 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "sinusoidal_encoding: length must be >= 0 and width even and >= 2 (got T=%" PRId64
        ", d=%" PRId64 ")",
        rows,
        width);
  if (!isfinite(base) || base <= 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "sinusoidal_encoding: base must be positive");
  if (offset < 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "sinusoidal_encoding: offset must be nonnegative");
  if ((rows && offset > INT64_MAX - (rows - 1)) ||
      !attention_table_fits(rows, width, sizeof(double)))
    return datamunge_error(
        DATAMUNGE_OVERFLOW, "sinusoidal_encoding: table size or position overflow");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_sinusoidal_encoding(
    int64_t rows,
    int64_t width,
    double  base,
    int64_t offset,
    double* output) {
  DATAMUNGE_TRY(datamunge_nn_sinusoidal_check(rows, width, base, offset));
  if (rows && !output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sinusoidal_encoding: missing table buffer");
  for (int64_t row = 0; row < rows; ++row)
    datamunge_nn_sinusoidal_row(row + offset, width, base, output + row * width);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_rotary_check(int64_t width, double base) {
  if (width < 2 || width % 2 != 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "rotary embedding: the feature size must be even and >= 2 (got %" PRId64 ")",
        width);
  if (!isfinite(base) || base <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rotary embedding: base must be positive");
  if (!attention_table_fits(1, width, sizeof(double)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "rotary embedding: frequency size overflow");
  return DATAMUNGE_OK;
}

/** @brief Check the pairing convention accepted by the public table functions. */
static bool rotary_layout_valid(datamunge_nn_RotaryLayout layout) {
  return layout == DATAMUNGE_NN_ROTARY_INTERLEAVED || layout == DATAMUNGE_NN_ROTARY_HALF_SPLIT;
}

/** @brief Expand compact frequencies into the two columns of every rotary pair. */
static void
rotary_frequencies(int64_t width, double base, datamunge_nn_RotaryLayout layout, double* output) {
  const int64_t               half = width / 2;
  const datamunge_nn_RopePlan plan = {half, base, 1.0};
  datamunge_nn_rope_frequencies_inline(&plan, output);
  if (layout == DATAMUNGE_NN_ROTARY_HALF_SPLIT) {
    memcpy(output + half, output, (size_t)half * sizeof(double));
  } else {
    for (int64_t pair = half; pair > 0;) {
      --pair;
      const double frequency = output[pair];
      output[2 * pair] = output[2 * pair + 1] = frequency;
    }
  }
}

datamunge_status datamunge_nn_rotary_frequencies(
    int64_t                   width,
    double                    base,
    datamunge_nn_RotaryLayout layout,
    double*                   output) {
  DATAMUNGE_TRY(datamunge_nn_rotary_check(width, base));
  if (!output || !rotary_layout_valid(layout))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "rotary embedding: missing frequency buffer or invalid layout");
  rotary_frequencies(width, base, layout, output);
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_rotary_tables_check(int64_t rows, int64_t width, double base, int64_t offset) {
  if (rows < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rotary_tables: length must be nonnegative");
  if (offset < 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "rotary embedding: position offset must be nonnegative (got %" PRId64 ")",
        offset);
  DATAMUNGE_TRY(datamunge_nn_rotary_check(width, base));
  if ((rows && offset > INT64_MAX - (rows - 1)) ||
      !attention_table_fits(rows, width, sizeof(double)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "rotary_tables: table size or position overflow");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_rotary_tables(
    int64_t                   rows,
    int64_t                   width,
    double                    base,
    int64_t                   offset,
    datamunge_nn_RotaryLayout layout,
    double*                   cosine,
    double*                   sine) {
  DATAMUNGE_TRY(datamunge_nn_rotary_tables_check(rows, width, base, offset));
  if (!rotary_layout_valid(layout) || (rows && (!cosine || !sine)))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "rotary_tables: missing table buffer or invalid layout");
  if (!rows)
    return DATAMUNGE_OK;
  // Keep the frequencies in the first cosine row until the other rows are filled.
  rotary_frequencies(width, base, layout, cosine);
  for (int64_t row = rows; row > 0;) {
    --row;
    const double position = (double)(row + offset);
    double*      c        = cosine + row * width;
    double*      s        = sine + row * width;
    for (int64_t column = 0; column < width; ++column) {
      const double angle = position * cosine[column];
      c[column]          = cos(angle);
      s[column]          = sin(angle);
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_alibi_slopes_check(int64_t heads) {
  if (heads < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "alibi_slopes: heads must be positive (got %" PRId64 ")",
        heads);
  if (!attention_table_fits(1, heads, sizeof(double)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "alibi_slopes: table size overflow");
  return DATAMUNGE_OK;
}

/** @brief Largest power-of-two head count in the ALiBi sequence. */
static int64_t alibi_power(int64_t heads) {
  int64_t power = 1;
  while (power <= heads / 2)
    power *= 2;
  return power;
}

/** @brief Select a slope from the primary sequence or its additional odd terms. */
static double alibi_slope(int64_t head, int64_t power) {
  return head < power ? pow(2.0, -8.0 * (double)(head + 1) / (double)power)
                      : pow(2.0, -4.0 * (double)(2 * (head - power) + 1) / (double)power);
}

datamunge_status datamunge_nn_alibi_slopes(int64_t heads, double* output) {
  DATAMUNGE_TRY(datamunge_nn_alibi_slopes_check(heads));
  if (!output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alibi_slopes: missing slope buffer");
  const int64_t power = alibi_power(heads);
  for (int64_t head = 0; head < heads; ++head)
    output[head] = alibi_slope(head, power);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_alibi_bias_check(int64_t heads, int64_t queries, int64_t keys) {
  if (queries < 0 || keys < 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "alibi_bias: lengths must be nonnegative (got Tq=%" PRId64 ", Tk=%" PRId64 ")",
        queries,
        keys);
  DATAMUNGE_TRY(datamunge_nn_alibi_slopes_check(heads));
  int64_t rows;
  if (keys &&
      (!conv_mul_i64(heads, queries, &rows) || !attention_table_fits(rows, keys, sizeof(double))))
    return datamunge_error(DATAMUNGE_OVERFLOW, "alibi_bias: table size overflow");
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_alibi_bias(int64_t heads, int64_t queries, int64_t keys, bool causal, double* output) {
  DATAMUNGE_TRY(datamunge_nn_alibi_bias_check(heads, queries, keys));
  if (!queries || !keys)
    return DATAMUNGE_OK;
  if (!output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alibi_bias: missing table buffer");
  const int64_t power = alibi_power(heads);
  for (int64_t head = 0; head < heads; ++head) {
    const double slope = alibi_slope(head, power);
    for (int64_t query = 0; query < queries; ++query) {
      const int64_t position = query + (keys - queries);
      for (int64_t key = 0; key < keys; ++key)
        *output++ = causal && key > position ? -1e9 : -slope * (double)llabs(position - key) + 0.0;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_relative_position_check(
    int64_t queries,
    int64_t keys,
    bool    bidirectional,
    int64_t buckets,
    int64_t max_distance) {
  if (queries < 0 || keys < 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "relative_position_buckets: lengths must be nonnegative (got Tq=%" PRId64 ", Tk=%" PRId64
        ")",
        queries,
        keys);
  if (buckets < 4 || (bidirectional && buckets % 2 != 0))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "relative_position_buckets: num_buckets must be >= 4 (and even when bidirectional), got "
        "%" PRId64,
        buckets);
  const int64_t exact = (bidirectional ? buckets / 2 : buckets) / 2;
  if (max_distance <= exact)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "relative_position_buckets: max_distance %" PRId64 " must exceed the exact range %" PRId64,
        max_distance,
        exact);
  if (!attention_table_fits(queries, keys, sizeof(int64_t)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "relative_position_buckets: table size overflow");
  return DATAMUNGE_OK;
}

/** @brief Bucket the signed query-minus-key displacement for one score diagonal. */
static int64_t relative_bucket(
    int64_t distance,
    bool    bidirectional,
    int64_t bins,
    int64_t exact,
    int64_t max_distance,
    double  log_range) {
  int64_t origin = 0;
  if (distance < 0) {
    if (!bidirectional)
      return 0;
    distance = -distance;
    origin   = bins;
  }
  if (distance <= exact)
    return origin + distance;
  if (distance >= max_distance || log_range == 0)
    return origin + bins - 1;
  const double ratio = log((double)distance / (double)exact) / log_range;
  const double extra = ratio * (double)(bins - exact);
  if (extra >= (double)(bins - exact))
    return origin + bins - 1;
  return origin + exact + (int64_t)extra;
}

datamunge_status datamunge_nn_relative_position_buckets(
    int64_t  queries,
    int64_t  keys,
    bool     bidirectional,
    int64_t  buckets,
    int64_t  max_distance,
    int64_t* output) {
  DATAMUNGE_TRY(
      datamunge_nn_relative_position_check(queries, keys, bidirectional, buckets, max_distance));
  if (!queries || !keys)
    return DATAMUNGE_OK;
  if (!output)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "relative_position_buckets: missing table buffer");
  const int64_t bins = bidirectional ? buckets / 2 : buckets, exact = bins / 2;
  const double  log_range = log((double)max_distance / (double)exact);
  const int64_t first     = keys - queries;
  for (int64_t key = 0; key < keys; ++key)
    output[key] = relative_bucket(first - key, bidirectional, bins, exact, max_distance, log_range);
  // Every entry after column zero repeats the preceding row's diagonal value.
  for (int64_t query = 1; query < queries; ++query) {
    int64_t* row = output + query * keys;
    row[0] = relative_bucket(first + query, bidirectional, bins, exact, max_distance, log_range);
    memcpy(row + 1, row - keys, (size_t)(keys - 1) * sizeof(int64_t));
  }
  return DATAMUNGE_OK;
}
