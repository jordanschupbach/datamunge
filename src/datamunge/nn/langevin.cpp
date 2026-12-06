/// @file langevin.cpp
/// @brief Connect the native formula to Tensor recording.

#include "datamunge/nn/langevin.hpp"

#include <datamunge/nn/langevin.h>

#include "ops_impl.hpp"

namespace datamunge::nn {

Tensor stochastic_gradient_langevin_step(
    const Tensor& position,
    const Tensor& potential_gradient,
    const Tensor& innovation,
    double        step) {
  const Tensor             inputs[] = {position, potential_gradient, innovation};
  detail::FormulaWorkspace workspace(inputs);
  const auto               backend = workspace.backend();
  return workspace.finish(datamunge_nn_stochastic_gradient_langevin_step(&backend, step));
}

} // namespace datamunge::nn
