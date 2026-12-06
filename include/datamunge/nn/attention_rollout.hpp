#pragma once

/// @file attention_rollout.hpp
/// @brief Residual attention rollout across self-attention layers.

#include <stdexcept>
#include <vector>

#include "datamunge/nn/ops.hpp"

namespace datamunge::nn {

/// @brief Residual transitions and their cumulative products.
/// @par Example
/// @code
/// dm::nn::AttentionRollout result;
/// @endcode
struct AttentionRollout {
  std::vector<Tensor> transitions; ///< Normalized [batch,tokens,tokens] map for each layer.
  std::vector<Tensor> cumulative;  ///< Transition products through each layer, in input order.
};

/// @brief Trace attention through residual self-attention layers.
/// Averages heads, adds the identity and normalizes over input tokens.
/// Each layer's transition multiplies the preceding cumulative map on the left.
/// @param layers Nonempty earlier-to-later sequence of nonnegative attention
/// weights [batch,heads,tokens,tokens] with shared batch, token count and floating dtype.
/// @return Each residual transition and cumulative rollout, retaining the batch axis.
/// @throws std::invalid_argument For incompatible or empty shapes or dtypes.
/// @par Example
/// @code
/// auto result=dm::nn::attention_rollout({dm::nn::full({1,2,3,3},1./3)});
/// @endcode
/// @par References
/// - Abnar and Zuidema (2020), Quantifying Attention Flow in Transformers.
///   https://aclanthology.org/2020.acl-main.385/
/// @see multi_head_attention()
AttentionRollout attention_rollout(const std::vector<Tensor>& layers);

} // namespace datamunge::nn
