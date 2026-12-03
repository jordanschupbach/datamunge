/// @file sqp.cpp
/// @brief SQP: C++ wrapper over the C API in sqp.h.
#include <datamunge/optim/sqp.hpp>

#include <datamunge/optim/sqp.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

SQP::SQP(SQPOptions options) : options_(options) {}

double SQP::optimize(EqualityConstrainedFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_SQPOptions options{options_.step_size, options_.regularization, options_.max_iterations, options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.equality(function);
  double value = 0.0;
  base::check(datamunge_optim_SQP_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
