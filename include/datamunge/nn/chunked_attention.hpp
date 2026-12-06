#pragma once

/// @file chunked_attention.hpp
/// @brief Exact scaled dot-product attention with CUDA score recomputation.

#include <datamunge/nn/tensor.hpp>

namespace datamunge::nn {

/// @brief Output and first derivatives of a weighted attention output sum.
/// @par Example
/// @code
/// const dm::nn::ChunkedAttentionResult empty_result{};
/// @endcode
struct ChunkedAttentionResult {
  Tensor output; ///< The normalized weighted values, one row per query.
  Tensor dq; ///< Derivative with respect to the queries.
  Tensor dk; ///< Derivative with respect to the keys.
  Tensor dv; ///< Derivative with respect to the values.
};

/// @brief Evaluate exact attention and its vector-Jacobian product on a CUDA context.
/// Scores are streamed with online softmax and recomputed in the backward pass.
/// Working storage grows linearly with the input and output sizes. Inputs
/// are expected to give finite dot products. This is an explicit first
/// derivative API suitable for numerical checks with an output adjoint.
/// @param context CUDA execution context.
/// @param q CPU Float64 query matrix [queries, width].
/// @param k CPU Float64 key matrix [keys, width].
/// @param v CPU Float64 value matrix [keys, value_width].
/// @param upstream CPU Float64 output adjoint [queries, value_width].
/// @param query_tile Number of rows per query tile, default 64.
/// @param key_tile Number of rows per key tile, default 96.
/// @return CPU Float64 output and derivatives, copied from CUDA after execution.
/// @throws std::invalid_argument Incompatible device, matrix geometry or tile size.
/// @throws std::runtime_error A CUDA program, allocation, dispatch or transfer failed.
/// @par Example
/// @code
/// const dm::compute::Context cuda({dm::compute::Backend::CUDA, 0});
/// const auto x = dm::nn::ones({4, 2}, dm::nn::DType::Float64);
/// const auto fit = dm::nn::cuda_chunked_attention(cuda, x, x, x, x, 2, 3);
/// @endcode
/// @par References
/// - Milakov and Gimelshein (2018), Online normalizer calculation for softmax,
///   https://arxiv.org/abs/1805.02867.
/// @see scaled_dot_product_attention()
ChunkedAttentionResult cuda_chunked_attention(
    const compute::Context& context, const Tensor& q, const Tensor& k,
    const Tensor& v, const Tensor& upstream, std::uint32_t query_tile = 64,
    std::uint32_t key_tile = 96);

} // namespace datamunge::nn
