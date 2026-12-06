/** @file chunked_attention.h
 *  @brief CUDA exact scaled dot-product attention and its first derivatives. C++: chunked_attention.hpp. */
#ifndef DATAMUNGE_NN_CHUNKED_ATTENTION_H
#define DATAMUNGE_NN_CHUNKED_ATTENTION_H

#include <datamunge/base/view.h>
#include <datamunge/compute/context.h>

DATAMUNGE_C_BEGIN

/** @brief Caller-owned, disjoint packed host destinations for attention and its derivatives.
 *  @see datamunge_nn_cuda_chunked_attention() */
typedef struct datamunge_nn_ChunkedAttentionResult {
  datamunge_mat_f64 output; /**< Weighted values of shape [queries, value_width]. */
  datamunge_mat_f64 dq;     /**< Derivative with the query matrix shape. */
  datamunge_mat_f64 dk;     /**< Derivative with the key matrix shape. */
  datamunge_mat_f64 dv;     /**< Derivative with the value matrix shape. */
} datamunge_nn_ChunkedAttentionResult;

/** @brief Evaluate exact attention and the vector-Jacobian product on a CUDA context.
 *
 *  Scores are streamed in tiles using online softmax, so device storage grows with
 *  the sizes of the input and output matrices. Inputs are nonempty borrowed host
 *  matrices with finite dot products. Signed strides are supported. Each input has
 *  at most UINT32_MAX logical elements.
 *  @param context Borrowed CUDA context.
 *  @param q Queries of shape [queries, width].
 *  @param k Keys of shape [keys, width].
 *  @param v Values of shape [keys, value_width].
 *  @param upstream Output adjoint of shape [queries, value_width].
 *  @param query_tile Positive number of query rows per tile.
 *  @param key_tile Positive number of key rows per tile.
 *  @param result Writable packed destinations with matching shapes. A download failure may leave partial results.
 *  @return DATAMUNGE_OK or an argument, size, allocation or CUDA error.
 *  @par Example
 *  @code{.c}
 *  const double scalar[] = {1};
 *  const datamunge_cmat_f64 x = datamunge_cmat_f64_of(scalar, 1, 1);
 *  double output, dq, dk, dv;
 *  const datamunge_nn_ChunkedAttentionResult result = {
 *    datamunge_mat_f64_of(&output, 1, 1), datamunge_mat_f64_of(&dq, 1, 1),
 *    datamunge_mat_f64_of(&dk, 1, 1), datamunge_mat_f64_of(&dv, 1, 1)};
 *  datamunge_nn_cuda_chunked_attention(cuda, x, x, x, x, 1, 1, result);
 *  @endcode
 *  @par References
 *  - Milakov and Gimelshein (2018), Online normalizer calculation for softmax,
 *    https://arxiv.org/abs/1805.02867. */
DATAMUNGE_C_API datamunge_status datamunge_nn_cuda_chunked_attention(
    datamunge_compute_Context* context, datamunge_cmat_f64 q, datamunge_cmat_f64 k,
    datamunge_cmat_f64 v, datamunge_cmat_f64 upstream, uint32_t query_tile, uint32_t key_tile,
    datamunge_nn_ChunkedAttentionResult result);

DATAMUNGE_C_END
#endif
