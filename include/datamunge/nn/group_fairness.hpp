#pragma once

/// @file group_fairness.hpp
/// @brief Group-conditioned rates for binary classifier audits.

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/group_fairness.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>

namespace datamunge::nn {

/// @brief Binary decision counts and rates for one group.
/// @par Example
/// @code
/// dm::nn::GroupFairnessRates group;
/// @endcode
struct GroupFairnessRates {
  std::size_t count=0; ///< Number of evaluated examples.
  std::size_t selected=0; ///< Number predicted positive.
  std::size_t positives=0; ///< Number labeled positive.
  std::size_t true_positives=0; ///< Positive labels predicted positive.
  std::size_t false_positives=0; ///< Negative labels predicted positive.
  std::optional<double> selection; ///< Predicted-positive fraction, undefined for empty groups.
  std::optional<double> tpr; ///< True-positive rate, undefined without positive labels.
  std::optional<double> fpr; ///< False-positive rate, undefined without negative labels.
};

/// @brief Compute selection, true-positive and false-positive rates by group.
/// @param scores Finite classifier scores.
/// @param truth Binary labels, one per score.
/// @param groups Integer group IDs in [0,group_count), one per score.
/// @param group_count Positive number of groups. Empty groups are retained.
/// @param threshold Finite inclusive threshold for predicting positive, default 0.5.
/// @return Counts and rates in group ID order.
/// @throws std::invalid_argument For mismatched vectors or invalid labels, IDs or scores.
/// @par Example
/// @code
/// auto rates=dm::nn::group_fairness_rates({.8,.3},{1,0},{0,1},2);
/// @endcode
/// @par References
/// - Hardt, Price and Srebro (2016), Equality of Opportunity in Supervised Learning.
///   https://arxiv.org/abs/1610.02413
/// @see group_fairness_gaps()
inline std::vector<GroupFairnessRates> group_fairness_rates(
    const std::vector<double>& scores,const std::vector<int>& truth,
    const std::vector<int>& groups,int group_count,double threshold=.5) {
  if (scores.size() != truth.size() || scores.size() != groups.size() ||
      group_count < 1 || !std::isfinite(threshold))
    throw std::invalid_argument("Invalid group fairness dimensions or threshold");
  std::array<datamunge_nn_GroupFairnessRates, 16> local;
  std::vector<datamunge_nn_GroupFairnessRates> heap;
  const auto count = static_cast<std::size_t>(group_count);
  auto* native = local.data();
  if (count > local.size()) {
    heap.resize(count);
    native = heap.data();
  }
  base::check(datamunge_nn_group_fairness_rates(scores.data(), truth.data(), groups.data(), scores.size(),
                                              group_count, threshold, native));
  const auto convert = [](datamunge_nn_OptionalRate r) -> std::optional<double> {
    if (r.defined) return r.value;
    return std::nullopt;
  };
  std::vector<GroupFairnessRates> result;
  result.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto& g = native[i];
    result.push_back({g.count, g.selected, g.positives, g.true_positives, g.false_positives,
                      convert(g.selection), convert(g.tpr), convert(g.fpr)});
  }
  return result;
}

/// @brief Pairwise absolute differences in binary classifier rates.
/// @par Example
/// @code
/// dm::nn::GroupFairnessGaps gaps;
/// @endcode
struct GroupFairnessGaps {
  std::optional<double> demographic_parity; ///< Absolute selection-rate gap.
  std::optional<double> tpr; ///< Absolute true-positive rate gap.
  std::optional<double> fpr; ///< Absolute false-positive rate gap.
  std::optional<double> equalized_odds; ///< Maximum of both conditional rate gaps, if both exist.
};

/// @brief Compare two groups, propagating undefined rates to their gaps.
/// @param first First group rates.
/// @param second Second group rates.
/// @return Pairwise demographic-parity and equalized-odds diagnostics.
/// @par Example
/// @code
/// auto r=dm::nn::group_fairness_rates({.8,.3},{1,0},{0,1},2);
/// auto gaps=dm::nn::group_fairness_gaps(r[0],r[1]);
/// @endcode
/// @see group_fairness_rates()
inline GroupFairnessGaps group_fairness_gaps(const GroupFairnessRates& first,
                                             const GroupFairnessRates& second) {
  const auto native = [](const GroupFairnessRates& g) {
    const auto rate = [](const std::optional<double>& r) -> datamunge_nn_OptionalRate {
      return {r.value_or(0.0), r.has_value()};
    };
    return datamunge_nn_GroupFairnessRates{
        g.count, g.selected, g.positives, g.true_positives, g.false_positives,
        rate(g.selection), rate(g.tpr), rate(g.fpr)};
  };
  const auto gaps = datamunge_nn_group_fairness_gaps(native(first), native(second));
  const auto convert = [](datamunge_nn_OptionalRate r) -> std::optional<double> {
    if (r.defined) return r.value;
    return std::nullopt;
  };
  return {convert(gaps.demographic_parity), convert(gaps.tpr), convert(gaps.fpr), convert(gaps.equalized_odds)};
}

}  // namespace datamunge::nn
