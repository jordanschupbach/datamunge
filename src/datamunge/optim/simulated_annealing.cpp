/// @file simulated_annealing.cpp
/// @brief SimulatedAnnealing: C++ wrapper over the C API in simulated_annealing.h.
#include <datamunge/optim/simulated_annealing.hpp>

#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/simulated_annealing.h>

#include <algorithm>

namespace datamunge::optim {
/// @brief History ownership and conversion.
namespace {

/// @brief Owns a C history until it has been copied.
struct HistoryGuard {
  datamunge_optim_AnnealingHistory h{}; ///< The C trace.
  ~HistoryGuard() { datamunge_optim_AnnealingHistory_free(&h); }
};

} // namespace

SimulatedAnnealing::SimulatedAnnealing(SimulatedAnnealingOptions options) : options_(options) {}

double SimulatedAnnealing::optimize(ArbitraryFunction& function, std::vector<double>& coordinates) const {
    return run(function, coordinates, nullptr);
}

double SimulatedAnnealing::optimize(ArbitraryFunction& function, std::vector<double>& coordinates, AnnealingHistory& history) const {
    history = {};
    return run(function, coordinates, &history);
}

double SimulatedAnnealing::run(ArbitraryFunction& function, std::vector<double>& coordinates, AnnealingHistory* history) const {
  const datamunge_optim_SimulatedAnnealingOptions options{options_.initial_temperature, options_.cooling_rate,
                                                          options_.max_iterations, options_.step_std_dev, options_.seed};
  // Run on a copy: the caller's point changes only once the history copy can no longer throw.
  std::vector<double> x = coordinates;
  detail::FunctionBridge bridge(&x);
  const auto table = bridge.arbitrary(function);
  HistoryGuard trace;
  double value = 0.0;
  const datamunge_status status = datamunge_optim_SimulatedAnnealing_optimize(
      &options, &table, x.data(), x.size(), &value, history ? &trace.h : nullptr);
  if (history) { // partial on failure, as the C++ loop recorded before throwing
    const auto& h = trace.h;
    history->temperature.assign(h.temperature, h.temperature + h.size);
    history->proposal_value.assign(h.proposal_value, h.proposal_value + h.size);
    history->current_value.assign(h.current_value, h.current_value + h.size);
    history->best_value.assign(h.best_value, h.best_value + h.size);
    history->accepted.assign(h.accepted, h.accepted + h.size);
  }
  base::check(status);
  std::copy(x.begin(), x.end(), coordinates.begin());
  return value;
}

} // namespace datamunge::optim
