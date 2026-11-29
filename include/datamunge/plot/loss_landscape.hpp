#pragma once
/// @file loss_landscape.hpp
/// @brief Loss along 1-D and 2-D slices through a trained parameter vector, with filter-normalised
///        random directions, for any model whose loss can be evaluated at a parameter vector.

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief Loss of the model when its parameters are set to the given flat vector.
using LossAtParameters = std::function<double(const std::vector<double>&)>;

/// @brief One contiguous block of the flat parameter vector (e.g. a weight matrix or a bias).
struct ParameterGroup {
  std::size_t size{0};  ///< Entries in the block.
  bool perturb{true};   ///< False keeps the block fixed (Li et al. do this for biases and norm parameters).
};

/// @brief A Gaussian direction rescaled block by block to the norm of the matching weights
///        ("filter normalisation"), so slices of differently scaled layers are comparable.
///
/// Each perturbed block of the direction is drawn from N(0, 1) and scaled to ‖w_block‖; blocks
/// with zero weights, and blocks with perturb = false, are zero in the direction.
/// @param weights Trained parameters, flattened.
/// @param groups Blocks covering @p weights in order.
/// @param seed Random seed.
/// @return The direction, same length as weights.
/// @throws std::invalid_argument If the group sizes do not sum to the length of weights.
/// @par Example
/// @code
/// const auto d = dm::graphics::filter_normalized_direction({3, 4, 1}, {{2, true}, {1, false}}, 7);
/// std::println("{:.6f} {}", std::hypot(d[0], d[1]), d[2]); // 5.000000 0
/// @endcode
/// @par References
/// - H. Li, Z. Xu, G. Taylor, C. Studer and T. Goldstein (2018). Visualizing the loss landscape of
///   neural nets. NeurIPS 31.
/// @see loss_slice(), loss_surface()
[[nodiscard]] std::vector<double> filter_normalized_direction(const std::vector<double>& weights, const std::vector<ParameterGroup>& groups,
                                                              std::uint64_t seed);

/// @brief Loss at θ + α d for each α.
/// @param loss Loss evaluator.
/// @param theta Centre parameters.
/// @param direction Direction (same length).
/// @param alphas Step multiples.
/// @return One loss per α.
/// @throws std::invalid_argument If lengths differ or theta is empty.
/// @par Example
/// @code
/// const auto l = dm::graphics::loss_slice([](const std::vector<double>& p) { return p[0] * p[0]; }, {1}, {1}, {-1, 0, 1});
/// std::println("{} {} {}", l[0], l[1], l[2]); // 0 1 4
/// @endcode
/// @see loss_surface()
[[nodiscard]] std::vector<double> loss_slice(const LossAtParameters& loss, const std::vector<double>& theta, const std::vector<double>& direction,
                                             const std::vector<double>& alphas);

/// @brief Loss at θ + α d₁ + β d₂ on a grid, laid out z[i][j] at (alphas[i], betas[j]) as
///        add_filled_contours() expects.
/// @param loss Loss evaluator.
/// @param theta Centre parameters.
/// @param first First direction.
/// @param second Second direction.
/// @param alphas Multiples of the first direction.
/// @param betas Multiples of the second direction.
/// @return The loss grid.
/// @throws std::invalid_argument If lengths differ or theta is empty.
/// @par Example
/// @code
/// const auto z = dm::graphics::loss_surface([](const std::vector<double>& p) { return p[0] + 10 * p[1]; }, {0, 0}, {1, 0}, {0, 1}, {0, 1}, {0, 1});
/// std::println("{} {}", z[1][0], z[0][1]); // 1 10
/// @endcode
/// @see loss_slice(), plot_loss_landscape()
[[nodiscard]] std::vector<std::vector<double>> loss_surface(const LossAtParameters& loss, const std::vector<double>& theta,
                                                            const std::vector<double>& first, const std::vector<double>& second,
                                                            const std::vector<double>& alphas, const std::vector<double>& betas);

/// @brief A named 1-D loss curve along one direction.
struct LossCurve {
  std::string name;             ///< Legend entry (e.g. "training, direction 1").
  std::vector<double> losses;   ///< One loss per α.
};

/// @brief Options for plot_loss_landscape().
struct LossLandscapeOptions {
  std::string title{"Loss landscape around the trained weights"};  ///< Layout title.
  std::string loss_label{"loss"};                                  ///< Axis and colour-bar label.
  bool log_scale{true};  ///< Contour levels evenly spaced in log10(loss) (needs positive losses).
  std::size_t levels{12};  ///< Number of contour bands.
};

/// @brief Draws 1-D loss curves (left) and the 2-D surface as filled contours with the trained
///        point marked (right).
///
/// Left subtitle: "at α = 0: L; rise at |α| = 1: r1, r2, …", the loss of the first curve at the
/// centre and each curve's rise from its centre to the larger of its values nearest α = ±1, in
/// legend order (at most four). Right subtitle: "centre c; grid minimum m at (a, b)". On a log
/// scale the colour bar is ticked at whole powers of ten (tick k is a loss of 10^k).
/// @param alphas Shared α values of the curves (must contain 0).
/// @param curves 1-D curves.
/// @param grid_alphas Grid values of the first direction (increasing).
/// @param grid_betas Grid values of the second direction (increasing; must contain 0 with grid_alphas).
/// @param surface loss_surface() output.
/// @param options Titles, scale and bands.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument For mismatched sizes, non-finite losses, or non-positive losses with log_scale.
/// @par Example
/// @code
/// const std::vector<double> a{-1, 0, 1};
/// const auto l = dm::graphics::plot_loss_landscape(a, {{"q", {2, 1, 3}}}, a, a, {{3, 2, 3}, {2, 1, 2}, {3, 2, 3}});
/// std::println("{}", l.panel(1).subtitle_text()); // centre 1; grid minimum 1 at (0, 0)
/// @endcode
/// @see loss_surface(), filter_normalized_direction(), add_filled_contours()
[[nodiscard]] RLayout plot_loss_landscape(const std::vector<double>& alphas, const std::vector<LossCurve>& curves,
                                          const std::vector<double>& grid_alphas, const std::vector<double>& grid_betas,
                                          const std::vector<std::vector<double>>& surface, const LossLandscapeOptions& options = {});

} // namespace datamunge::graphics
