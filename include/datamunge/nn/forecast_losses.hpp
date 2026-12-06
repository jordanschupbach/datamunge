#pragma once

/// @file forecast_losses.hpp
/// @brief Ordered quantile outputs and a mean pinball objective.

#include <datamunge/nn/ops.hpp>
#include <stdexcept>

namespace datamunge::nn {

/// @brief Decode a center and two softplus gaps into ordered quantiles.
/// @param raw CPU Float32 or Float64 matrix [rows,3] in center, lower-gap, upper-gap order.
/// @return Differentiable [rows,3] matrix in lower, center, upper order.
/// @throws std::invalid_argument Incompatible shape, dtype, or device.
/// @par Example
/// @code
/// const auto q = dm::nn::ordered_quantile_forecast(dm::nn::zeros({1,3}));
/// std::println("{}", q.size(1)); // 3
/// @endcode
/// @see quantile_forecast_loss(), softplus()
[[nodiscard]] Tensor ordered_quantile_forecast(const Tensor& raw);

/// @brief Average the pinball loss over rows and quantile levels.
/// @param forecast CPU Float32 or Float64 matrix [rows, quantiles].
/// @param actual Observed values [rows,1] with the same dtype.
/// @param levels Same-dtype CPU vector of quantile probabilities strictly between zero and one.
/// @return Scalar loss with a gradient with respect to forecast.
/// @throws std::invalid_argument Incompatible dimensions, devices, or levels.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto loss=n::quantile_forecast_loss(n::zeros({1,1}),n::ones({1,1}),n::tensor({.5}));
/// std::println("{}", loss.item()); // 0.5
/// @endcode
/// @par References
/// - Koenker and Bassett (1978), Regression Quantiles, https://doi.org/10.2307/1913643
/// @see ordered_quantile_forecast()
[[nodiscard]] Tensor
quantile_forecast_loss(const Tensor& forecast, const Tensor& actual, const Tensor& levels);

} // namespace datamunge::nn
