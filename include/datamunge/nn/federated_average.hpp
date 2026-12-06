#pragma once

/// @file federated_average.hpp
/// @brief Sample-count-weighted aggregation of client model tensors.

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "datamunge/nn/ops.hpp"

namespace datamunge::nn {

/// @brief Average compatible client tensors weighted by their sample counts.
/// @param clients Nonempty sequence of model tensors with identical shape and floating dtype.
/// @param counts Nonnegative sample counts in client order, with positive total.
/// @return Weighted mean in the client tensor dtype.
/// @throws std::invalid_argument For invalid counts or incompatible client tensors.
/// @par Example
/// @code
/// auto merged=dm::nn::federated_average({dm::nn::zeros({2}),dm::nn::ones({2})},{1,3});
/// @endcode
/// @par References
/// - McMahan et al. (2017), Communication-Efficient Learning of Deep Networks from
///   Decentralized Data. https://proceedings.mlr.press/v54/mcmahan17a.html
Tensor federated_average(
    const std::vector<Tensor>&       clients,
    const std::vector<std::int64_t>& counts);

} // namespace datamunge::nn
