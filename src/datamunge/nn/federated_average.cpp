/// @file federated_average.cpp
/// @brief Connect the native formula to Tensor recording.

#include "datamunge/nn/federated_average.hpp"

#include <datamunge/nn/federated_average.h>

#include "ops_impl.hpp"

namespace datamunge::nn {

Tensor federated_average(
    const std::vector<Tensor>&       clients,
    const std::vector<std::int64_t>& counts) {
  detail::FormulaWorkspace workspace(clients);
  const auto               backend = workspace.backend();
  return workspace.finish(
      datamunge_nn_federated_average(&backend, counts.data(), counts.size(), clients.size()));
}

} // namespace datamunge::nn
