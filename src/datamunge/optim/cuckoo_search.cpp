/// @file cuckoo_search.cpp
/// @brief CuckooSearch wrapper over the C implementation (cuckoo_search.h).
#include <datamunge/optim/cuckoo_search.h>

#include <datamunge/optim/cuckoo_search.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

CuckooSearch::CuckooSearch(CuckooSearchOptions options) : options_(options) {}

double CuckooSearch::optimize(
    ArbitraryFunction&         function,
    std::vector<double>&       coordinates,
    const std::vector<double>& lower_bound,
    const std::vector<double>& upper_bound) const {
  const datamunge_optim_CuckooSearchOptions options{
      options_.population_size,
      options_.discovery_rate,
      options_.levy_beta,
      options_.step_scale,
      options_.max_iterations,
      options_.tolerance,
      options_.seed};
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_CuckooSearch_optimize(
      &options,
      &table,
      coordinates.data(),
      coordinates.size(),
      lower_bound.data(),
      lower_bound.size(),
      upper_bound.data(),
      upper_bound.size(),
      &value));
  return value;
}

} // namespace datamunge::optim
