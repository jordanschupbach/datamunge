/// @file fista.cpp
/// @brief FISTA wrapper over the C implementation (fista.h).
#include <datamunge/optim/fista.h>

#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/fista.hpp>

namespace datamunge::optim {

FISTA::FISTA(FISTAOptions options) : options_(options) {}

double FISTA::optimize(ProximalFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_FISTAOptions options{
      options_.step_size, options_.max_iterations, options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto             table = bridge.proximal(function);
  double                 value = 0.0;
  base::check(datamunge_optim_FISTA_optimize(
      &options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
