/// @file
/// @brief Top-k metrics for filtered recommendation rankings.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include "datamunge/base/bridge.hpp"
#include "datamunge/nn/recommendation_metrics.h"
#include "datamunge/nn/tensor.hpp"

namespace datamunge::nn {

/// @brief Per-user and macro-averaged metrics from a filtered ranking.
///
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto result = n::recommendation_metrics(n::from_vector<float>({2,1},{1,2}),
///     n::from_vector<int>({0,1},{1,2}), n::from_vector<int>({0,0},{1,2}), {2});
/// std::print("{:.1f}\n", result.averages.to_vector<double>()[2]); // 0.5
/// @endcode
/// @see recommendation_metrics()
struct RecommendationMetrics {
  Tensor ranked; ///< Int64 item IDs [users, max cutoff], padded with -1.
  Tensor per_user; ///< Float64 metrics [users, cutoffs, 3], NaN for excluded users.
  Tensor averages; ///< Float64 macro averages [cutoffs, 3], in the same metric order.
  std::int64_t eligible_users; ///< Number of users with at least one eligible positive item.
};

/// @brief Compute filtered top-k hit rate, graded NDCG, and reciprocal rank.
///
/// Exclude seen items from both the scored and ideal lists. Score ties use
/// ascending zero-based column IDs. A positive grade is relevant. NDCG uses
/// gain 2^grade - 1 and discount 1/log2(rank + 1), for one-based ranks.
/// Users with no eligible positive item do not enter any macro average.
/// The metric order is hit rate, NDCG, reciprocal rank.
/// @param scores Finite Float32 or Float64 CPU matrix [users, items] with positive extents.
/// @param relevance CPU matrix of integer grades in [0,30], same shape as scores.
/// @param seen CPU matrix of finite mask values, same shape as scores. Nonzero means seen.
/// @param cutoffs Nonempty list of positive cutoffs, preserved in input order. Cutoffs
/// larger than the eligible catalog use every eligible item.
/// @return Ranked IDs, metrics by user and cutoff, averages, and number of eligible users.
/// @throws std::invalid_argument Undefined inputs, mismatched shapes, non-CPU tensors,
/// invalid scores, grades, masks or cutoffs, or no eligible users.
///
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto result = n::recommendation_metrics(n::from_vector<float>({2,1},{1,2}),
///     n::from_vector<int>({0,1},{1,2}), n::from_vector<int>({1,0},{1,2}), {1});
/// std::print("{:.1f}\n", result.averages.to_vector<double>()[0]); // 1.0
/// @endcode
/// @par References
/// - Järvelin and Kekäläinen (2002), Cumulated Gain-Based Evaluation of IR Techniques.
///   https://doi.org/10.1145/582415.582418
/// @see RecommendationMetrics, ranking_weights()
inline RecommendationMetrics recommendation_metrics(
    const Tensor& scores, const Tensor& relevance, const Tensor& seen,
    const std::vector<int>& cutoffs) {
  if (!scores.defined() || !relevance.defined() || !seen.defined() ||
      (scores.dtype() != DType::Float32 && scores.dtype() != DType::Float64) ||
      scores.shape().size() != 2 || scores.size(0) <= 0 || scores.size(1) <= 0 ||
      scores.shape() != relevance.shape() || scores.shape() != seen.shape()) {
    throw std::invalid_argument("recommendation_metrics: invalid shapes or cutoffs");
  }
  std::int64_t max_k;
  base::check(datamunge_nn_recommendation_max_cutoff(cutoffs.data(), cutoffs.size(), &max_k));
  for (const auto* input : {&scores, &relevance, &seen}) {
    if (input->device().backend != compute::Backend::CPU) {
      throw std::invalid_argument("recommendation_metrics: expected CPU tensors");
    }
  }

  const auto users = scores.size(0), items = scores.size(1);
  const auto cutoff_count = static_cast<std::int64_t>(cutoffs.size());
  const Tensor score = scores.detach().to(DType::Float64).contiguous();
  const Tensor grade = relevance.detach().to(DType::Float64).contiguous();
  const Tensor mask = seen.detach().to(DType::Float64).contiguous();
  RecommendationMetrics out{
      empty({users, max_k}, DType::Int64), empty({users, cutoff_count, 3}, DType::Float64),
      empty({cutoff_count, 3}, DType::Float64), 0};
  base::check(datamunge_nn_recommendation_metrics(
      score.data_ptr<double>(), grade.data_ptr<double>(), mask.data_ptr<double>(), users, items,
      cutoffs.data(), cutoffs.size(), out.ranked.data_ptr<std::int64_t>(), out.per_user.data_ptr<double>(),
      out.averages.data_ptr<double>(), &out.eligible_users));
  return out;
}

} // namespace datamunge::nn
