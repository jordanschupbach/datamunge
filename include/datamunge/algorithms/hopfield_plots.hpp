#pragma once
/// @file hopfield_plots.hpp
/// @brief Graphics for energy-based recurrent networks: weight-matrix heatmap and energy at every
///        single-unit update during recall (Hopfield networks, Boltzmann-machine sweeps, …).
///        Stored patterns can be drawn as images with stats::plot_image_grid().

#include <datamunge/algorithms/hopfield_network.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::algorithms {

/// @brief Draws a square weight matrix as a diverging heatmap centred at zero.
///
/// Subtitle: "N units; a to b; P% positive off the diagonal; symmetric, zero diagonal" (or "not
/// symmetric" / "nonzero diagonal" when that fails, tolerance 1e-12).
/// @param weights N × N matrix.
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument If the matrix is empty or not square.
/// @par Example
/// @code
/// const auto p = dm::algorithms::plot_weight_matrix({{0, 1}, {1, 0}});
/// std::println("{}", p.subtitle_text()); // 2 units; 0 to 1; 100% positive off the diagonal; symmetric, zero diagonal
/// @endcode
/// @see plot_recall_energy()
[[nodiscard]] graphics::RPlot plot_weight_matrix(const std::vector<std::vector<double>>& weights, const std::string& title = "Weight matrix");

/// @brief Energy after every single-unit decision of a recall, with the decisions that flipped a unit.
struct EnergyPath {
  std::vector<double> energy;             ///< Energy before the first decision, then after each decision.
  std::vector<std::size_t> flips;         ///< 1-based decision numbers at which a unit changed sign.
  std::size_t sweep_length{0};            ///< Decisions per sweep (the number of units), 0 if unknown.
};

/// @brief Reconstructs the energy after each neuron decision of a recorded Hopfield recall.
///
/// Uses E' = E − (after − before) · field for the updated neuron, exact for symmetric weights
/// with zero diagonal, starting from the trace's initial energy.
/// @param trace A trace from hopfield_recall_trace().
/// @return The energy path; sweep_length is the number of neurons.
/// @par Example
/// @code
/// const auto net = dm::algorithms::hopfield_train_checked({{1, -1, 1}});
/// const auto p = dm::algorithms::hopfield_update_energies(dm::algorithms::hopfield_recall_trace(net, {1, 1, 1}, 100, 0));
/// std::println("{} -> {}; flips {}", p.energy.front(), p.energy.back(), p.flips.size()); // 0.3333333333333333 -> -1; flips 1
/// @endcode
/// @see plot_recall_energy()
[[nodiscard]] EnergyPath hopfield_update_energies(const HopfieldRecallTrace& trace);

/// @brief Draws energy against decision number, marks flips and sweep boundaries.
///
/// Subtitle: "energy a to b over U decisions; F flips; never increases" (or "increases at K
/// decisions" when some step rises by more than 1e-9 · max(1, |E|)).
/// @param path Energies (at least one) with flips and sweep length.
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument If the path is empty or a flip index is out of range.
/// @par Example
/// @code
/// std::println("{}", dm::algorithms::plot_recall_energy({{3, 1, 1, 0}, {1, 3}, 2}).subtitle_text()); // energy 3 to 0 over 3 decisions; 2 flips; never increases
/// @endcode
/// @see hopfield_update_energies()
[[nodiscard]] graphics::RPlot plot_recall_energy(const EnergyPath& path, const std::string& title = "Energy during recall");

} // namespace datamunge::algorithms
