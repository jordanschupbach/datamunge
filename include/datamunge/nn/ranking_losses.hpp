#pragma once

/// @file ranking_losses.hpp
/// @brief Query-grouped ranking objectives and NDCG diagnostics.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "datamunge/nn/ops.hpp"

namespace datamunge::nn {

/// @brief Internal stable ordering and discounted-gain operations.
namespace ranking_detail {

/// @brief Check common ranking geometry.
/// @param scores Scores [N,D].
/// @param grades Relevance grades [N,D].
void validate(const Tensor& scores, const Tensor& grades);

/// @brief Stable descending order, keeping the original order for ties.
/// @param values A finite query row.
/// @return Ordered document indices.
std::vector<std::size_t> order(std::span<const double> values);

/// @brief Discounted cumulative gain of one ranked list.
/// @param gain Nonnegative gain for each document.
/// @param ranked Document indices in rank order.
/// @param discount Discount factor per rank.
/// @return Sum of discounted gains.
double dcg(
    std::span<const double>      gain,
    std::span<const std::size_t> ranked,
    std::span<const double>      discount);

} // namespace ranking_detail

/// @brief Compute full-list NDCG and pairwise logistic weights query by query.
///
/// Ties retain document order. An all-zero query contributes zero weights
/// and is excluded from the mean NDCG. LambdaRank weights use absolute
/// NDCG changes from swapping two documents in the current score order.
/// The weights are detached, as required by the LambdaRank update.
/// @param scores Finite score matrix [N,D].
/// @param grades Finite nonnegative relevance grades [N,D] with representable exponential gains.
/// @param lambda True for NDCG-swap weights, false for unit RankNet preferences.
/// @return Mean NDCG (zero if no positive queries) and weights [N,D,D].
/// @throws std::invalid_argument Invalid geometry, scores or grades.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// auto [ndcg, weights] = n::ranking_weights(n::tensor({{2.,1.}}),n::tensor({{1.,0.}}),true);
/// // NDCG is one.
/// @endcode
/// @par References
/// - Burges (2010), From RankNet to LambdaRank to LambdaMART.
///   https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/
std::pair<double, Tensor> ranking_weights(const Tensor& scores, const Tensor& grades, bool lambda);

/// @brief Average the summed pairwise logistic loss over queries.
/// @param scores Score matrix [N,D].
/// @param weights Nonnegative preference weights [N,D,D], ordered preferred then other.
/// @return Differentiable scalar RankNet or LambdaRank objective with fixed weights.
/// @throws std::invalid_argument Invalid geometry.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// auto scores=n::zeros({1,2});
/// auto weights=n::ranking_weights(scores,n::tensor({{1.,0.}}),false).second;
/// auto loss=n::pairwise_ranking_loss(scores,weights); // log(2)
/// @endcode
/// @see ranking_weights()
Tensor pairwise_ranking_loss(const Tensor& scores, const Tensor& weights);

/// @brief Average the ListNet top-one cross entropy over queries.
/// @param scores Predicted logits [N,D].
/// @param grades Relevance logits [N,D] defining a softmax target.
/// @return Differentiable scalar cross entropy.
/// @throws std::invalid_argument Invalid geometry.
/// @par Example
/// @code
/// auto loss=dm::nn::listnet_loss(dm::nn::zeros({1,2}),dm::nn::ones({1,2})); // log(2)
/// @endcode
/// @par References
/// - Cao et al. (2007), Learning to Rank: From Pairwise Approach to Listwise Approach.
///   https://doi.org/10.1145/1273496.1273513
Tensor listnet_loss(const Tensor& scores, const Tensor& grades);
} // namespace datamunge::nn
