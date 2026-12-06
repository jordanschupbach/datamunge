#pragma once

/// @file linear_counterfactual.hpp
/// @brief Minimum-cost recourse for a linear logit under box constraints.

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/linear_counterfactual.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace datamunge::nn {

/// @brief Find the closest box-constrained input reaching a minimum linear score.
///
/// Minimizes half the sum of weighted squared coordinate changes. Equal
/// lower and upper bounds fix a coordinate. Returns the input unchanged
/// when it already reaches the threshold. Uses scalar dual bisection.
/// @param input Finite original input inside the box.
/// @param weight Finite linear score coefficients.
/// @param cost Finite positive squared-distance weights.
/// @param lower Finite lower bounds.
/// @param upper Finite upper bounds.
/// @param bias Finite linear score intercept.
/// @param target Finite minimum desired score.
/// @return Approximate optimum, or nullopt when the maximum valid score is below target.
/// @throws std::invalid_argument For nonfinite inputs, incompatible sizes, invalid bounds or costs.
/// @par Example
/// @code
/// auto x=dm::nn::linear_counterfactual({0},{1},{1},{0},{1},0,.5);
/// @endcode
inline std::optional<std::vector<double>> linear_counterfactual(
    const std::vector<double>& input,const std::vector<double>& weight,
    const std::vector<double>& cost,const std::vector<double>& lower,
    const std::vector<double>& upper,double bias,double target) {
  const auto count = input.size();
  if (!count || weight.size() != count || cost.size() != count || lower.size() != count ||
      upper.size() != count || !std::isfinite(bias) || !std::isfinite(target))
    throw std::invalid_argument("Invalid linear counterfactual dimensions or score");
  std::vector<double> result(count);
  bool feasible;
  base::check(datamunge_nn_linear_counterfactual(input.data(), weight.data(), cost.data(), lower.data(),
                                               upper.data(), count, bias, target, result.data(), &feasible));
  if (!feasible) return std::nullopt;
  return result;
}

}  // namespace datamunge::nn
