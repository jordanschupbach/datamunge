/// @file hopfield_analysis.cpp
/// @brief Hopfield noise study and state image plot (wrappers over
///        datamunge/algorithms/hopfield_analysis.h).
#include <datamunge/algorithms/hopfield_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/algorithms/hopfield_analysis.h>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
constexpr std::size_t kNeurons = DATAMUNGE_ALGORITHMS_HOPFIELD_STUDY_NEURONS;

std::vector<int> signs(const int* v) { return std::vector<int>(v, v + kNeurons); }

HopfieldRecallTrace take_trace(const datamunge_algorithms_HopfieldRecallTrace& c, const int* initial) {
  HopfieldRecallTrace t;
  const std::size_t n = c.run.n;
  t.initial_state     = signs(initial);
  t.initial_energy    = c.initial_energy;
  t.captured_entries  = c.captured_entries;
  t.sweeps.reserve(c.sweep_count);
  for (std::size_t k = 0; k < c.sweep_count; ++k) {
    HopfieldSweep s;
    s.sweep         = c.sweeps[k].sweep;
    s.flips         = c.sweeps[k].flips;
    s.energy_before = c.sweeps[k].energy_before;
    s.energy_after  = c.sweeps[k].energy_after;
    if (n) {
      s.order.assign(c.orders + k * n, c.orders + (k + 1) * n);
      s.state_after.assign(c.states_after + k * n, c.states_after + (k + 1) * n);
      s.updates.reserve(n);
      for (std::size_t i = 0; i < n; ++i) {
        const auto& u = c.updates[k * n + i];
        s.updates.push_back({u.neuron, u.field, u.before, u.after});
      }
    }
    t.sweeps.push_back(std::move(s));
  }
  t.run = hopfield_detail_c::take(c.run);
  return t;
}
} // namespace

HopfieldExperiment hopfield_original_experiment(
    std::size_t   trials_per_level,
    std::uint64_t data_seed,
    std::size_t   max_trials) {
  datamunge_algorithms_HopfieldExperiment c{};
  base::check(datamunge_algorithms_hopfield_original_experiment(
      trials_per_level, data_seed, max_trials, std::vector<HopfieldNoiseTrial>{}.max_size(), &c));
  const base::Handle<datamunge_algorithms_HopfieldExperiment, datamunge_algorithms_HopfieldExperiment_free> owned(&c);
  HopfieldExperiment e;
  for (const auto& m : c.memories)
    e.memories.push_back(signs(m));
  e.network.weights.reserve(c.n);
  for (std::size_t i = 0; i < c.n; ++i)
    e.network.weights.emplace_back(c.weights + i * c.n, c.weights + (i + 1) * c.n);
  for (const auto& r : c.random_states)
    e.random_states.push_back(signs(r));
  e.probe       = signs(c.probe);
  e.probe_trace = take_trace(c.probe_trace, c.probe);
  e.trials.reserve(c.trial_count);
  for (std::size_t i = 0; i < c.trial_count; ++i) {
    const auto&        t = c.trials[i];
    HopfieldNoiseTrial trial;
    trial.noise_percent    = t.noise_percent;
    trial.recall_seed      = t.recall_seed;
    trial.probe            = signs(t.probe);
    trial.recall           = hopfield_detail_c::take(t.recall);
    trial.initial_distance = t.initial_distance;
    trial.final_distance   = t.final_distance;
    e.trials.push_back(std::move(trial));
  }
  e.summaries.reserve(DATAMUNGE_ALGORITHMS_HOPFIELD_STUDY_LEVELS);
  for (const auto& s : c.summaries) {
    HopfieldNoiseSummary summary;
    summary.noise_percent           = s.noise_percent;
    summary.trials                  = s.trials;
    summary.exact_recoveries        = s.exact_recoveries;
    summary.no_change_stops         = s.no_change_stops;
    summary.mean_initial_distance   = s.mean_initial_distance;
    summary.bit_agreement           = s.bit_agreement;
    summary.exact_recovery_fraction = s.exact_recovery_fraction;
    e.summaries.push_back(summary);
  }
  return e;
}

graphics::RPlot hopfield_states_plot(
    const std::vector<std::vector<int>>& states,
    std::string                          title,
    std::size_t                          max_cells) {
  std::vector<const int*>  pointers;
  std::vector<std::size_t> sizes;
  pointers.reserve(states.size());
  sizes.reserve(states.size());
  for (const auto& row : states) {
    pointers.push_back(row.data());
    sizes.push_back(row.size());
  }
  auto p = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_algorithms_hopfield_states_plot(b.c(), pointers.data(), sizes.data(), states.size(),
                                                          datamunge_text{title.data(), title.size()}, max_cells));
  }
  return p;
}
} // namespace datamunge::algorithms
