/// @file hopfield_plots.cpp
/// @brief Weight-matrix heatmaps and per-decision recall energy (wrapper over hopfield_plots.h).

#include <datamunge/algorithms/hopfield_plots.hpp>

#include <datamunge/algorithms/hopfield_plots.h>
#include <datamunge/base/bridge.hpp>

#include "../plot/detail/builder.hpp"

namespace datamunge::algorithms {

graphics::RPlot plot_weight_matrix(const std::vector<std::vector<double>>& W, const std::string& title) {
  const auto rows = graphics::detail::rows(W);
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_algorithms_plot_weight_matrix(b.c(), rows.data(), rows.size(), base::text(title)));
  return p;
}

EnergyPath hopfield_update_energies(const HopfieldRecallTrace& t) {
  std::vector<datamunge_algorithms_HopfieldUpdate> updates;
  std::size_t total = 0;
  for (const auto& sweep : t.sweeps) total += sweep.updates.size();
  updates.reserve(total);
  for (const auto& sweep : t.sweeps)
    for (const auto& u : sweep.updates) updates.push_back({u.neuron, u.field, u.before, u.after});
  struct Owner {
    datamunge_algorithms_EnergyPath c{};
    ~Owner() { datamunge_algorithms_EnergyPath_free(&c); }
  } owner;
  base::check(datamunge_algorithms_hopfield_update_energies(t.initial_state.size(), t.initial_energy, updates.data(), updates.size(),
                                                            &owner.c));
  EnergyPath p;
  p.energy.assign(owner.c.energy, owner.c.energy + owner.c.energy_size);
  p.flips.assign(owner.c.flips, owner.c.flips + owner.c.flips_size);
  p.sweep_length = owner.c.sweep_length;
  return p;
}

graphics::RPlot plot_recall_energy(const EnergyPath& path, const std::string& title) {
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_algorithms_plot_recall_energy(b.c(), path.energy.data(), path.energy.size(), path.flips.data(), path.flips.size(),
                                                      path.sweep_length, base::text(title)));
  return p;
}

} // namespace datamunge::algorithms
