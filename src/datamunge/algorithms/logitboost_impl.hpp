#pragma once
/// @file logitboost_impl.hpp
/// @brief Private shared adapter for native LogitBoost model values.
#include <datamunge/algorithms/logitboost.h>

#include <datamunge/algorithms/logitboost.hpp>

namespace datamunge::algorithms::logitboost_detail {
/// @brief Copies a C model.
inline LogitBoostModel from_c(const datamunge_algorithms_LogitBoostModel& m) {
  LogitBoostModel out;
  out.stumps.reserve(m.round_count);
  for (std::size_t k = 0; k < m.round_count; ++k) {
    const auto& s = m.stumps[k];
    out.stumps.push_back({s.feature, s.threshold, s.left_value, s.right_value});
  }
  if (m.round_count)
    out.log_likelihood.assign(m.log_likelihood, m.log_likelihood + m.round_count);
  return out;
}
} // namespace datamunge::algorithms::logitboost_detail
