/// @file interior_point.cpp
/// @brief InteriorPoint: C++ wrapper over the C API in interior_point.h.
#include <datamunge/optim/interior_point.hpp>

#include <datamunge/optim/interior_point.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

InteriorPoint::InteriorPoint(InteriorPointOptions options) : options_(options) {}

double InteriorPoint::optimize(InequalityConstrainedFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_InteriorPointOptions options{options_.step_size, options_.initial_barrier, options_.barrier_decay, options_.max_outer_iterations, options_.inner_iterations};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.inequality(function);
  double value = 0.0;
  base::check(datamunge_optim_InteriorPoint_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
