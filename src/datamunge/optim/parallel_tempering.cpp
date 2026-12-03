/// @file parallel_tempering.cpp
/// @brief ParallelTempering: C++ wrapper over the C API in parallel_tempering.h.
#include <datamunge/optim/parallel_tempering.hpp>

#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/parallel_tempering.h>

#include <algorithm>

namespace datamunge::optim {
/// @brief History ownership and conversion.
namespace {

/// @brief Owns a C history until it has been copied.
struct HistoryGuard {
  datamunge_optim_TemperingHistory h{}; ///< The C trace.
  ~HistoryGuard() { datamunge_optim_TemperingHistory_free(&h); }
};

/// @brief Copies the C trace @p h into @p history.
/// @param h The C trace (row-major per-sweep tables).
/// @param history Receives the trace.
void copy_history(const datamunge_optim_TemperingHistory& h, TemperingHistory& history) {
  const std::size_t r = h.num_replicas;
  history.temperatures.assign(h.temperatures, h.temperatures + r);
  history.accepted.resize(h.sweeps);
  history.value.resize(h.sweeps);
  history.replica.resize(h.sweeps);
  for (std::size_t s = 0; s < h.sweeps; ++s) {
    history.accepted[s].assign(h.accepted + s * r, h.accepted + (s + 1) * r);
    history.value[s].assign(h.value + s * r, h.value + (s + 1) * r);
    history.replica[s].assign(h.replica + s * r, h.replica + (s + 1) * r);
  }
  history.best_value.assign(h.best_value, h.best_value + h.sweeps);
  history.swaps.reserve(h.swap_count);
  for (std::size_t k = 0; k < h.swap_count; ++k)
    history.swaps.push_back({h.swaps[k].sweep, h.swaps[k].slot, h.swaps[k].probability, h.swaps[k].accepted != 0});
}

} // namespace

ParallelTempering::ParallelTempering(ParallelTemperingOptions options) : options_(options) {}

double ParallelTempering::optimize(ArbitraryFunction& function, std::vector<double>& coordinates) const {
    return run(function, coordinates, nullptr);
}

double ParallelTempering::optimize(ArbitraryFunction& function, std::vector<double>& coordinates, TemperingHistory& history) const {
    history = {};
    return run(function, coordinates, &history);
}

double ParallelTempering::run(ArbitraryFunction& function, std::vector<double>& coordinates, TemperingHistory* history) const {
  const datamunge_optim_ParallelTemperingOptions options{options_.num_replicas,      options_.initial_temperature,
                                                         options_.final_temperature, options_.step_std_dev,
                                                         options_.swap_interval,     options_.max_sweeps,
                                                         options_.seed};
  // Run on a copy: the caller's point changes only once the history copy can no longer throw.
  std::vector<double> x = coordinates;
  detail::FunctionBridge bridge(&x);
  const auto table = bridge.arbitrary(function);
  HistoryGuard trace;
  double value = 0.0;
  const datamunge_status status = datamunge_optim_ParallelTempering_optimize(
      &options, &table, x.data(), x.size(), &value, history ? &trace.h : nullptr);
  if (history) copy_history(trace.h, *history); // partial on failure, as the C++ loop recorded
  base::check(status);
  std::copy(x.begin(), x.end(), coordinates.begin());
  return value;
}

} // namespace datamunge::optim
