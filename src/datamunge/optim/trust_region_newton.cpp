/// @file trust_region_newton.cpp
/// @brief TrustRegionNewton wrapper over the C implementation (trust_region_newton.h).
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/trust_region_newton.h>
#include <datamunge/optim/trust_region_newton.hpp>
namespace datamunge::optim {
TrustRegionNewton::TrustRegionNewton(TrustRegionNewtonOptions o) : options_(o) {}
double TrustRegionNewton::optimize(HessianFunction& f, std::vector<double>& x) const {
  const datamunge_optim_TrustRegionNewtonOptions options{options_.initial_radius, options_.max_radius,
                                                         options_.max_iterations, options_.tolerance};
  detail::FunctionBridge bridge(&x);
  const auto table = bridge.hessian(f);
  double value = 0.0;
  base::check(datamunge_optim_TrustRegionNewton_optimize(&options, &table, x.data(), x.size(), &value));
  return value;
}
} // namespace datamunge::optim
