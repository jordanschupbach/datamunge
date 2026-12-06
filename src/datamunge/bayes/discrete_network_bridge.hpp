#pragma once
/// @file discrete_network_bridge.hpp
/// @brief Private bridge for wrappers that consume a native discrete Bayesian network.

#include <datamunge/bayes/discrete_network.h>
#include <datamunge/bayes/discrete_network.hpp>

namespace datamunge::bayes {

/// @brief Gives Bayesian-network wrappers access to the underlying C model.
struct DiscreteNetworkAccess {
  /// @brief Borrows a network handle from the facade.
  /// @param network Owner of the native network.
  /// @return The immutable handle, or null for a moved-from network.
  static const datamunge_bayes_DiscreteBayesianNetwork* get(const DiscreteBayesianNetwork& network) noexcept {
    return network.native_.get();
  }
};

/// @brief Converts pairs into the named fields of the native assignment records.
/// @param values Assignments in caller order.
/// @return Copied records in the same order.
inline std::vector<datamunge_bayes_DiscreteAssignment> native_assignments(const DiscreteAssignments& values) {
  std::vector<datamunge_bayes_DiscreteAssignment> result;
  result.reserve(values.size());
  for (const auto& [node, state] : values) result.push_back({node, state});
  return result;
}

} // namespace datamunge::bayes
