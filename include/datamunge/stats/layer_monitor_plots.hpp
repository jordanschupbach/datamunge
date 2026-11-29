#pragma once
/// @file layer_monitor_plots.hpp
/// @brief Per-layer training monitors for any layered model: gradient norms (gradient flow) and
///        update-to-weight ratios over training on a log axis, and weight or activation
///        histograms at chosen steps with the share of zero values and dead units.

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief One positive quantity per recorded step for one layer.
struct LayerTrace {
  std::string name;            ///< Layer name.
  std::vector<double> values;  ///< Value at each recorded step.
};

/// @brief Draws per-layer gradient norms against the step on a log10 axis (layers coloured from
///        input to output), the usual check for vanishing or exploding gradients.
///
/// Subtitle: "at step S: largest NAME a, smallest NAME b (ratio r)" for the last step.
/// @param steps Recorded step numbers.
/// @param layers Layers in input-to-output order, each with one positive value per step.
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument If layers is empty, lengths differ from steps, or a value is not positive and finite.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_gradient_flow({0, 1}, {{"first", {0.01, 0.001}}, {"last", {1, 0.5}}});
/// std::println("{}", p.subtitle_text()); // at step 1: largest last 0.5, smallest first 0.001 (ratio 500)
/// @endcode
/// @par References
/// - X. Glorot and Y. Bengio (2010). Understanding the difficulty of training deep feedforward neural networks. AISTATS, 249–256.
/// @see plot_update_ratios(), plot_layer_histograms()
[[nodiscard]] graphics::RPlot plot_gradient_flow(const std::vector<double>& steps, const std::vector<LayerTrace>& layers,
                                                 const std::string& title = "Gradient norm by layer");

/// @brief Draws per-layer ratios |Δw| / |w| (Frobenius norms) of update size to weight size against the step on a
///        log10 axis, with a reference line (1e-3 is a common rule of thumb).
///
/// Subtitle: "at step S: NAME a to NAME b; reference R" (smallest to largest at the last step).
/// @param steps Recorded step numbers.
/// @param layers Ratios per layer and step (positive).
/// @param reference Reference ratio drawn as a horizontal line (≤ 0 to omit).
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument As plot_gradient_flow().
/// @par Example
/// @code
/// const auto p = dm::stats::plot_update_ratios({0, 1}, {{"a", {1e-3, 2e-3}}, {"b", {1e-2, 1e-4}}});
/// std::println("{}", p.subtitle_text()); // at step 1: b 0.0001 to a 0.002; reference 0.001
/// @endcode
/// @par References
/// - A. Karpathy. CS231n notes: monitoring the learning process (ratio of updates to weights). https://cs231n.github.io/neural-networks-3/
/// @see plot_gradient_flow()
[[nodiscard]] graphics::RPlot plot_update_ratios(const std::vector<double>& steps, const std::vector<LayerTrace>& layers, double reference = 1e-3,
                                                 const std::string& title = "Update-to-weight ratio by layer");

/// @brief Values of every layer at one moment of training (weights, or activations on a batch).
struct LayerSnapshot {
  std::string label;                          ///< Moment, e.g. "step 0".
  std::vector<std::vector<double>> layers;    ///< One value list per layer (activations row-major: samples × units).
};

/// @brief Draws one panel per layer with a density histogram (outline) of its values for each
///        snapshot overlaid, so distributions can be compared across training.
///
/// Each panel's subtitle gives, in snapshot order, the share of values exactly zero and, when
/// @p units is given, the number of dead units (zero or negative for every sample):
/// "zero a% → b%; dead c → d of U" (the legend names the snapshots).
/// @param layer_names One name per layer.
/// @param snapshots Snapshots (at least one) with one value list per layer.
/// @param units Optional units per layer for activations (each list's size must be a multiple); empty for weights.
/// @param bins Histogram bins per panel (shared across snapshots).
/// @param value_label x-axis label.
/// @return A 1 × layers layout.
/// @throws std::invalid_argument If sizes disagree, a list is empty, bins is zero, or a value is not finite.
/// @par Example
/// @code
/// const auto l = dm::stats::plot_layer_histograms({"h"}, {{"end", {{0, 1, 0, 2}}}}, {2});
/// std::println("{}", l.panel(0).subtitle_text()); // zero 50.0%; dead 1 of 2
/// @endcode
/// @see plot_gradient_flow()
[[nodiscard]] graphics::RLayout plot_layer_histograms(const std::vector<std::string>& layer_names, const std::vector<LayerSnapshot>& snapshots,
                                                      const std::vector<std::size_t>& units = {}, std::size_t bins = 30,
                                                      const std::string& value_label = "value");

} // namespace datamunge::stats
