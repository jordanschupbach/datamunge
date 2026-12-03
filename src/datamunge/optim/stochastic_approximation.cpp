/// @file
/// @brief StochasticApproximation as a wrapper over the C implementation
///        (stochastic_approximation.h).

#include <datamunge/optim/stochastic_approximation.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/stochastic_approximation.hpp>

namespace datamunge::optim {

StochasticApproximation::StochasticApproximation(StochasticApproximationOptions options)
    : options_(options) {}

double StochasticApproximation::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                                         const std::vector<double>& lower,
                                         const std::vector<double>& upper) const {
  datamunge_optim_StochasticApproximationOptions o{};
  o.evaluations        = options_.evaluations;
  o.seed               = options_.seed;
  o.method             = static_cast<datamunge_optim_StochasticApproximationMethod>(options_.method);
  o.gain               = options_.gain;
  o.perturbation       = options_.perturbation;
  o.stability          = options_.stability;
  o.gain_decay         = options_.gain_decay;
  o.perturbation_decay = options_.perturbation_decay;
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_StochasticApproximation_optimize(&o, &table, coordinates.data(), coordinates.size(),
                                                               lower.data(), lower.size(), upper.data(),
                                                               upper.size(), &value));
  return value;
}

} // namespace datamunge::optim
