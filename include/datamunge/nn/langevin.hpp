#pragma once

/// @file langevin.hpp
/// @brief Euler transitions with explicit Gaussian innovations for posterior sampling.

#include <cmath>
#include <datamunge/nn/ops.hpp>
#include <stdexcept>

namespace datamunge::nn {

/// @brief Advance stochastic-gradient Langevin dynamics by one step.
/// The drift uses one half of the negative-log-density gradient and the
/// innovation has standard deviation sqrt(step). The caller controls the
/// minibatch gradient estimate, step schedule and random number stream.
/// @param position Current floating tensor of positions.
/// @param potential_gradient Gradient of the negative log density, same shape and dtype.
/// @param innovation Caller-supplied standard Gaussian values, same shape and dtype.
/// @param step Finite positive step size.
/// @return Updated positions with differentiable arithmetic.
/// @throws std::invalid_argument Invalid shapes, dtypes or step size.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// auto next = n::stochastic_gradient_langevin_step(
///     n::zeros({2, 3}), n::zeros({2, 3}), n::ones({2, 3}), .01);
/// @endcode
/// @par References
/// - Welling and Teh (2011), Bayesian Learning via Stochastic Gradient Langevin Dynamics.
///   https://icml.cc/2011/papers/398_icmlpaper.pdf
Tensor stochastic_gradient_langevin_step(
    const Tensor& position,
    const Tensor& potential_gradient,
    const Tensor& innovation,
    double        step);

} // namespace datamunge::nn
