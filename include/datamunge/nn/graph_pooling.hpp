/// @file
/// @brief Soft and hard dense graph pooling with explicit node assignments.
#pragma once

#include <datamunge/nn/ops.hpp>
#include <stdexcept>

namespace datamunge::nn {

/// @brief Own pooled features, coarsened adjacency and node assignments.
///
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto pool = n::graph_topk_pool(n::ones({1,2,1}), n::ones({1,2,2}),
///                                     n::tensor({1.,2.}, {1,2}), 1);
/// // pool.adjacency.shape() == {1,1,1}.
/// @endcode
/// @see coarsen_graph(), graph_topk_pool()
struct GraphPool {
  Tensor features;   ///< [B,K,F] pooled node features.
  Tensor adjacency;  ///< [B,K,K] coarsened edge weights.
  Tensor assignment; ///< [B,K,N] assignment of original nodes to pooled nodes.
};

/// @brief Pool a batch of dense graphs by a shared feature and adjacency assignment.
///
/// Computes SX and SAS^T. A soft assignment supports DiffPool and retains
/// gradients. A one-hot assignment selects the induced subgraph.
/// @param features [B,N,F] Float32/64 node features.
/// @param adjacency [B,N,N] original adjacency, same dtype as features.
/// @param assignment [B,K,N] assignment, same dtype as features.
/// @return New pooled features and adjacency, and a handle to the supplied assignment.
/// @throws std::invalid_argument For incompatible shapes or dtypes.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto pool = n::coarsen_graph(n::ones({1,2,1}), n::ones({1,2,2}), n::ones({1,1,2}));
/// // pool.features.item() == 2 and pool.adjacency.item() == 4.
/// @endcode
/// @par References
/// - Ying et al. (2018), Hierarchical Graph Representation Learning with
///   Differentiable Pooling, https://arxiv.org/abs/1806.08804
/// @see graph_topk_pool()
GraphPool coarsen_graph(const Tensor& features, const Tensor& adjacency, const Tensor& assignment);

/// @brief Retain the highest-scoring nodes and gate their features using tanh.
///
/// Retains entries in descending score order, breaking ties by node index.
/// The hard assignment is discrete. Score gradients flow through the selected
/// feature gates. Supply normalized projection scores for TopK or
/// neighborhood-aware scores for SAGPool.
/// @param features [B,N,F] Float32/64 node features.
/// @param adjacency [B,N,N] original adjacency, same dtype as features.
/// @param scores [B,N] finite node scores, same dtype as features.
/// @param keep Number of nodes to keep in each graph, between 1 and N.
/// @return Gated features, induced adjacency, and one-hot selection.
/// @throws std::invalid_argument For incompatible shapes, dtypes or count.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto pool = n::graph_topk_pool(n::ones({1,2,1}), n::ones({1,2,2}),
///                                     n::tensor({1.,2.}, {1,2}), 1);
/// // pool.assignment contains [0,1].
/// @endcode
/// @par References
/// - Gao and Ji (2019), Graph U-Nets, https://arxiv.org/abs/1905.05178
/// - Lee, Lee, and Kang (2019), Self-Attention Graph Pooling, https://arxiv.org/abs/1904.08082
/// @see top_k(), coarsen_graph()
GraphPool graph_topk_pool(
    const Tensor& features,
    const Tensor& adjacency,
    const Tensor& scores,
    std::int64_t  keep);

} // namespace datamunge::nn
