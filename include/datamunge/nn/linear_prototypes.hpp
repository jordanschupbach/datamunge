/// @file
/// @brief Regularized class prototypes for linear image scores.
#pragma once

#include <cmath>
#include <stdexcept>

#include "datamunge/nn/ops.hpp"

namespace datamunge::nn {

/// @brief Solve a box-constrained prototype problem for each linear score.
///
/// Maximizes the score of the displacement from a uniform gray image,
/// minus half the penalty times the squared displacement norm. Each
/// coordinate has a known optimum before clipping, which can be used
/// to verify the iterative solution.
/// @param directions Signed Float32 or Float64 linear score rows [classes,pixels].
/// @param penalty Positive quadratic penalty.
/// @param steps Number of projected ascent steps from midgray.
/// @param rate Positive step size smaller than twice the inverse penalty.
/// @return Iterative prototypes in [0,1], shaped like directions.
/// @throws std::invalid_argument Invalid score geometry or optimization settings.
/// @par Example
/// @code
/// const auto scores = dm::nn::tensor({.25, -.25}, {1, 2});
/// const auto images = dm::nn::fit_linear_prototypes(scores, 1.0, 1, .5); // {0.625, 0.375}.
/// @endcode
Tensor fit_linear_prototypes(const Tensor& directions, double penalty, int steps, double rate);

} // namespace datamunge::nn
