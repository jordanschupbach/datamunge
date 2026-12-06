/// @file factorization_machine.cpp
/// @brief Connect the native formula to Tensor recording.

#include "datamunge/nn/factorization_machine.hpp"

#include <datamunge/nn/factorization_machine.h>

#include "ops_impl.hpp"

namespace datamunge::nn {

Tensor factorized_interactions(const Tensor& features, const Tensor& factors) {
  const Tensor             inputs[] = {features, factors};
  detail::FormulaWorkspace workspace(inputs);
  const auto               backend = workspace.backend();
  return workspace.finish(datamunge_nn_factorized_interactions(&backend));
}

} // namespace datamunge::nn
