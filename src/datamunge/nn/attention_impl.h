/** @file attention_impl.h
 *  @brief Native layout validation, dispatch rules, and workspace hooks for the Tensor adapter. */
#ifndef DATAMUNGE_NN_ATTENTION_IMPL_H
#define DATAMUNGE_NN_ATTENTION_IMPL_H

#include <datamunge/nn/attention.h>

#include "gemm.h"

DATAMUNGE_C_BEGIN

/** @brief Selectable attention implementation codes shared with AttentionImpl. */
typedef enum datamunge_nn_AttentionMode {
  DATAMUNGE_NN_ATTENTION_AUTO,  /**< Use the tiled kernel when eligible. */
  DATAMUNGE_NN_ATTENTION_PLAIN, /**< Materialize the attention weights. */
  DATAMUNGE_NN_ATTENTION_FUSED  /**< Use the tiled kernel or report incompatible options. */
} datamunge_nn_AttentionMode;

/** @brief Validate q, k and v suffixes and select the scale. */
datamunge_status datamunge_nn_attention_parameters(
    datamunge_nn_ShapeSpan q,
    datamunge_nn_ShapeSpan k,
    datamunge_nn_ShapeSpan v,
    double                 requested_scale,
    double*                scale);

/** @brief Validate attention dropout before packing any Tensor operands. */
datamunge_status datamunge_nn_attention_dropout(double rate);

/** @brief Select the fused path for nonempty valid query and key shapes. */
bool datamunge_nn_attention_auto_fuse(
    int64_t queries,
    int64_t keys,
    bool    weights,
    double  dropout,
    bool    bias_gradient);

/** @brief Select the requested implementation or report incompatible forced options. */
datamunge_status datamunge_nn_attention_use_fused(
    int     mode,
    int64_t queries,
    int64_t keys,
    bool    weights,
    double  dropout,
    bool    bias_gradient,
    bool*   fused);

/** @brief Flatten leading-axis strided offsets for a validated broadcast mask. */
datamunge_status datamunge_nn_attention_batch_offsets(
    datamunge_nn_ShapeSpan lead,
    const int64_t*         strides,
    int64_t                offset,
    int64_t*               output);

/** @brief Check that a mask shape broadcasts exactly to the score shape. */
datamunge_status datamunge_nn_attention_mask_shape(
    datamunge_nn_ShapeSpan mask,
    datamunge_nn_ShapeSpan scores,
    const char*            operation);

/** @brief Resolve a negative Tensor mask extent using the existing reshape rules. */
datamunge_status datamunge_nn_attention_mask_extent(int64_t extent, bool first, int64_t* resolved);

/** @brief Check the strided lengths before allocating the full causal padding mask. */
datamunge_status datamunge_nn_causal_padding_lengths(
    int64_t        batches,
    int64_t        tokens,
    const int64_t* lengths,
    int64_t        stride);

/** @brief Require time and feature axes for either rotary application overload. */
datamunge_status datamunge_nn_apply_rotary_rank(size_t rank);

/** @brief Native attention forward with an optional per-worker GEMM panel cache. */
datamunge_status datamunge_nn_attention_forward_work(
    const datamunge_nn_AttentionProblem* problem,
    void*                                output,
    void*                                logsumexp,
    const datamunge_nn_BlasMemory*       memory);

/** @brief Native attention backward with an optional per-worker GEMM panel cache. */
datamunge_status datamunge_nn_attention_backward_work(
    const datamunge_nn_AttentionProblem* problem,
    const void*                          output,
    const void*                          logsumexp,
    const void*                          gradient,
    void*                                query_gradient,
    void*                                key_gradient,
    void*                                value_gradient,
    const datamunge_nn_BlasMemory*       memory);

/** @brief Validate the sinusoidal table dimensions and position range before allocation. */
datamunge_status
datamunge_nn_sinusoidal_check(int64_t rows, int64_t width, double base, int64_t offset);

/** @brief Validate width and base before allocating repeated rotary frequencies. */
datamunge_status datamunge_nn_rotary_check(int64_t width, double base);

/** @brief Validate the rotary table dimensions and position range before allocation. */
datamunge_status
datamunge_nn_rotary_tables_check(int64_t rows, int64_t width, double base, int64_t offset);

/** @brief Validate the ALiBi slope buffer size before allocation. */
datamunge_status datamunge_nn_alibi_slopes_check(int64_t heads);

/** @brief Validate the full ALiBi table dimensions before allocation. */
datamunge_status datamunge_nn_alibi_bias_check(int64_t heads, int64_t queries, int64_t keys);

/** @brief Validate the relative position table dimensions and logarithmic range. */
datamunge_status datamunge_nn_relative_position_check(
    int64_t queries,
    int64_t keys,
    bool    bidirectional,
    int64_t buckets,
    int64_t max_distance);

DATAMUNGE_C_END
#endif
