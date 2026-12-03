#pragma once

/// @file
/// @brief Shared validation, scaling and accounting for boxed optimizers.

#include "boxed_search_detail.h"

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/function_types.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace datamunge::optim::detail {

/// @brief Check the dimension, order and finiteness of the box and the work budget.
/// @param dimension Coordinate vector size.
/// @param lower Lower bounds.
/// @param upper Upper bounds.
/// @param budget Objective-call budget.
/// @throws std::invalid_argument The bounds, dimension or budget are invalid.
inline void validate_box(std::size_t dimension, const std::vector<double>& lower,
                  const std::vector<double>& upper, std::size_t budget) {
  base::check(datamunge_optim_detail_validate_box(dimension, lower.data(), lower.size(), upper.data(), upper.size(),
                                                  budget));
}

/// @brief Clamp a finite start and express it in unit-box coordinates.
/// @param start Finite start, clamped in place.
/// @param lower Valid lower bounds.
/// @param upper Valid upper bounds.
/// @return Clamped point in the unit box, zero on fixed axes.
/// @throws std::invalid_argument Nonfinite start.
inline std::vector<double> normalize_start(std::vector<double>& start, const std::vector<double>& lower,
                                    const std::vector<double>& upper) {
  std::vector<double> unit(start.size());
  base::check(datamunge_optim_detail_normalize_start(start.data(), start.size(), lower.data(), upper.data(),
                                                     unit.data()));
  return unit;
}

/// @brief Score one trial and require a finite value.
/// @param function Borrowed objective.
/// @param point Feasible trial coordinates.
/// @return Finite observed value.
/// @throws std::domain_error The objective returns a nonfinite value.
inline double score(ArbitraryFunction& function, const std::vector<double>& point) {
  FunctionBridge bridge(&point);
  const auto table = bridge.arbitrary(function);
  double value = 0.0;
  base::check(datamunge_optim_detail_score(&table, point.data(), point.size(), &value));
  return value;
}


/// @brief Count all real nested objective calls and remember the best trial.
class CountingObjective final : public ArbitraryFunction {
public:
  /// @brief Borrow the real objective for one optimizer run.
  /// @param function Objective to score.
  explicit CountingObjective(ArbitraryFunction& function) : function_(function) {}

  /// @brief Score and retain the trial under a caller-managed budget.
  /// @param coordinates Feasible trial.
  /// @return Finite observed value.
  double evaluate(const std::vector<double>& coordinates) override {
    const auto value = score(function_, coordinates);
    ++calls;
    if (value < best_value) {
      best = coordinates;
      best_value = value;
    }
    return value;
  }

  std::size_t calls{}; ///< Completed objective calls.
  std::vector<double> best; ///< Earliest best point.
  double best_value{std::numeric_limits<double>::infinity()}; ///< Best observed loss.

private:
  ArbitraryFunction& function_; ///< Borrowed objective.
};

} // namespace datamunge::optim::detail
