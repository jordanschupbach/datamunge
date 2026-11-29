#pragma once
/// @file mean_shift_plots.hpp
/// @brief Mode-seeking paths, basins of attraction and the kernel density surface of Gaussian mean shift.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Gaussian mean-shift trajectory from @p start: repeatedly moves to the kernel-weighted
///        mean of the observations, as fit_mean_shift() does for each observation.
/// @param data Observations (rows).
/// @param start Starting point (one value per column).
/// @param bandwidth Kernel standard deviation (> 0).
/// @param max_iterations Maximum number of updates.
/// @param tolerance Stop when a step is shorter than this fraction of the bandwidth.
/// @return Visited points, including the start; each is one value per column.
/// @throws std::invalid_argument For a non-positive bandwidth, no observations, or a start of the wrong width.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(2, 1, {-1, 1});
/// std::println("{}", dm::stats::mean_shift_path(x, {0.5}, 2.0).back()[0] < 1e-6); // true
/// @endcode
/// @see fit_mean_shift(), plot_mean_shift()
[[nodiscard]] std::vector<std::vector<double>> mean_shift_path(const linalg::DenseMatrix<double>& data, const std::vector<double>& start,
                                                               double bandwidth, std::size_t max_iterations = 300, double tolerance = 1e-8);

/// @brief Options for plot_mean_shift().
struct MeanShiftPlotOptions {
  std::size_t resolution{60};            ///< Grid cells per side for the density surface and basins.
  std::size_t contour_levels{6};         ///< Density contour lines, evenly spaced below the highest mode.
  std::size_t max_iterations{300};       ///< Iterations per trajectory.
  std::string x_label{"x1"};             ///< X-axis label.
  std::string y_label{"x2"};             ///< Y-axis label.
};

/// @brief Draws two-dimensional Gaussian mean shift: basins of attraction (shaded by the mode a
///        start in each grid cell reaches), contours of the kernel density, the path from every
///        observation to its mode, and the modes as crosses.
///
/// Modes come from fit_mean_shift(); each grid start is assigned to the nearest of them. The box is
/// the data range padded by one bandwidth. The subtitle reads "bandwidth h: K modes holding a, b, …
/// observations; paths take up to S steps".
/// @param data Observations (n × 2).
/// @param bandwidth Kernel standard deviation (> 0).
/// @param options Grid, contours and labels.
/// @return The plot.
/// @throws std::invalid_argument If @p data does not have two columns, or as fit_mean_shift().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(4, 2, {0, 0, 0.2, 0, 3, 3, 3.2, 3});
/// std::println("{}", dm::stats::plot_mean_shift(x, 0.3, {.resolution = 10}).subtitle_text().substr(0, 41)); // bandwidth 0.3: 2 modes holding 2, 2 obser
/// @endcode
/// @par References
/// - D. Comaniciu and P. Meer (2002). Mean shift: a robust approach toward feature space analysis. IEEE TPAMI 24(5), 603–619.
/// - M. Á. Carreira-Perpiñán (2007). Gaussian mean-shift is an EM algorithm. IEEE TPAMI 29(5), 767–776.
/// @see mean_shift_path(), fit_mean_shift()
[[nodiscard]] graphics::RPlot plot_mean_shift(const linalg::DenseMatrix<double>& data, double bandwidth, const MeanShiftPlotOptions& options = {});

} // namespace datamunge::stats
