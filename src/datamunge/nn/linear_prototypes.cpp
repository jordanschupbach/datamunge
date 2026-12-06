/// @file linear_prototypes.cpp
/// @brief Connect the native formula to Tensor recording.

#include "datamunge/nn/linear_prototypes.hpp"

#include <datamunge/nn/linear_prototypes.h>

#include "ops_impl.hpp"

namespace datamunge::nn {

Tensor fit_linear_prototypes(const Tensor& directions, double penalty, int steps, double rate) {
  detail::FormulaWorkspace workspace(std::span(&directions, 1));
  const auto               backend = workspace.backend();
  return workspace.finish(datamunge_nn_fit_linear_prototypes(&backend, penalty, steps, rate));
}

} // namespace datamunge::nn
