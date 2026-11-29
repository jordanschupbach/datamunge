#pragma once
/// @file reconstruction_plots.hpp
/// @brief Reconstruction error against the number of retained components, and image grids
///        comparing original and reconstructed observations, for any low-rank model.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Relative reconstruction error of one data set across component counts.
struct ReconstructionCurve {
  std::string name;                    ///< Legend name (e.g. "training", "held out").
  std::vector<std::size_t> components; ///< Component counts.
  std::vector<double> relative_error;  ///< Σ(x − x̂)² / Σ(x − x̄)², x̄ the column means of the data passed in.
};

/// @brief Computes the relative reconstruction error of @p data for each component count, using
///        any model's reconstruction function.
/// @param name Curve name.
/// @param data Observations, n × p.
/// @param reconstruct Returns the n × p reconstruction of @p data from k components.
/// @param components Component counts to evaluate.
/// @return The curve.
/// @throws std::invalid_argument If @p data is empty or constant, @p components is empty, or a reconstruction has the wrong shape.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> X(2, 2, {0, 0, 2, 2});
/// const auto c = dm::stats::reconstruction_error_curve("t", X, [&](std::size_t k) {
///   return k == 0 ? dm::linalg::DenseMatrix<double>(2, 2, {1, 1, 1, 1}) : X; }, {0, 1});
/// std::println("{} {}", c.relative_error[0], c.relative_error[1]); // 1 0
/// @endcode
/// @par References
/// - C. Eckart and G. Young (1936). The approximation of one matrix by another of lower rank. Psychometrika 1, 211–218.
/// @see plot_reconstruction_error(), PCA::reconstruct()
[[nodiscard]] ReconstructionCurve reconstruction_error_curve(const std::string& name, const linalg::DenseMatrix<double>& data,
                                                             const std::function<linalg::DenseMatrix<double>(std::size_t)>& reconstruct,
                                                             const std::vector<std::size_t>& components);

/// @brief Draws relative reconstruction error against the number of components, one line per
///        curve, with a grey guide at @p threshold.
///
/// The subtitle names, per curve, the fewest components below the threshold ("below 10%: NAME
/// k = K; …", "none" if never).
/// @param curves Curves to draw.
/// @param threshold Relative-error level for the guide and subtitle.
/// @return The plot.
/// @throws std::invalid_argument If @p curves is empty or a curve is empty.
/// @par Example
/// @code
/// const dm::stats::ReconstructionCurve c{"train", {0, 1, 2}, {1, 0.3, 0.05}};
/// std::println("{}", dm::stats::plot_reconstruction_error({c}).subtitle_text()); // below 10%: train k = 2
/// @endcode
/// @see reconstruction_error_curve()
[[nodiscard]] graphics::RPlot plot_reconstruction_error(const std::vector<ReconstructionCurve>& curves, double threshold = 0.1);

/// @brief Draws row-major images (one per vector) as a grid of grey heatmaps on one shared
///        intensity scale, dark for high values, titled by @p titles.
/// @param images Images, each of length width × height (row-major, top row first).
/// @param width Pixels per row.
/// @param titles One title per image (may be empty strings).
/// @param columns Images per row of the grid.
/// @return The layout.
/// @throws std::invalid_argument If @p images is empty, @p width is 0, an image length is not a multiple of width or differs from the first, or titles has the wrong length.
/// @par Example
/// @code
/// const auto l = dm::stats::plot_image_grid({{0, 1, 1, 0}, {1, 0, 0, 1}}, 2, {"a", "b"}, 2);
/// std::println("{}", l.panel(1).title_text()); // b
/// @endcode
/// @see reconstruction_error_curve()
[[nodiscard]] graphics::RLayout plot_image_grid(const std::vector<std::vector<double>>& images, std::size_t width, const std::vector<std::string>& titles,
                                                std::size_t columns);

} // namespace datamunge::stats
