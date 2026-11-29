#pragma once
/// @file functional_boxplot.hpp
/// @brief Modified band depth and the functional boxplot (Sun and Genton 2011) for curves on a
///        shared grid.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <vector>

namespace datamunge::fda {

/// @brief Modified band depth with bands from pairs of curves (López-Pintado and Romo 2009).
///
/// For each curve, the share of grid points at which it lies inside the band of a pair of curves,
/// averaged over all pairs (including pairs that contain the curve itself). Computed from pointwise
/// ranks as \f$\big(\tfrac1m\sum_t (r_t-1)(n-r_t) + n - 1\big)/\binom n2\f$, as R's `fda::fbplot`
/// does; ties take average ranks.
/// @param curves Curves (rows) on a shared grid (columns); at least two curves.
/// @return One depth per curve in (0, 1]; larger is more central.
/// @throws std::invalid_argument If there are fewer than two curves or no grid points.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> c(3, 2, {0, 0, 1, 1, 2, 2});
/// const auto d = dm::fda::modified_band_depth(c);
/// std::println("{:.3f} {:.3f}", d[0], d[1]); // 0.667 1.000
/// @endcode
/// @par References
/// - S. López-Pintado and J. Romo (2009). On the concept of depth for functional data. JASA 104, 718–734.
/// @see functional_boxplot()
[[nodiscard]] std::vector<double> modified_band_depth(const linalg::DenseMatrix<double>& curves);

/// @brief The parts of a functional boxplot.
struct FunctionalBoxplot {
  std::vector<double> depth;            ///< Modified band depth of each curve.
  std::size_t median{0};                ///< Index of the deepest curve.
  std::vector<std::size_t> central;     ///< Indices of the deepest ⌈central_fraction · n⌉ curves.
  std::vector<double> central_lower;    ///< Pointwise minimum of the central curves.
  std::vector<double> central_upper;    ///< Pointwise maximum of the central curves.
  std::vector<double> fence_lower;      ///< central_lower − factor × (central_upper − central_lower).
  std::vector<double> fence_upper;      ///< central_upper + factor × (central_upper − central_lower).
  std::vector<double> whisker_lower;    ///< Pointwise minimum of the non-outlying curves.
  std::vector<double> whisker_upper;    ///< Pointwise maximum of the non-outlying curves.
  std::vector<std::size_t> outliers;    ///< Curves crossing a fence at some grid point, in index order.
};

/// @brief Computes a functional boxplot: median, central region, fences, whiskers and outliers.
/// @param curves Curves (rows) on a shared grid; at least two.
/// @param factor Fence inflation of the central region's pointwise range (Sun and Genton use 1.5).
/// @param central_fraction Share of deepest curves forming the central region, in (0, 1].
/// @return The boxplot parts.
/// @throws std::invalid_argument As modified_band_depth(), or if factor is negative or central_fraction is outside (0, 1].
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> c(5, 2, {0, 0, 1, 1, 2, 2, 3, 3, 30, 30});
/// const auto b = dm::fda::functional_boxplot(c);
/// std::println("{} {}", b.median, b.outliers.size()); // 2 1
/// @endcode
/// @par References
/// - Y. Sun and M. G. Genton (2011). Functional boxplots. J. Comput. Graph. Stat. 20, 316–334.
/// @see plot_functional_boxplot(), modified_band_depth()
[[nodiscard]] FunctionalBoxplot functional_boxplot(const linalg::DenseMatrix<double>& curves, double factor = 1.5, double central_fraction = 0.5);

/// @brief Draws a functional boxplot: all non-outlying curves faintly, the central region as a
///        filled band, whiskers, the median curve in black and outliers in red labelled by
///        1-based index.
///
/// The subtitle reads "N curves; median curve M; K outlier(s): i, j" (1-based indices).
/// @param grid Grid points (one per column).
/// @param curves Curves (rows).
/// @param factor Fence inflation (see functional_boxplot()).
/// @return The plot.
/// @throws std::invalid_argument If grid and curves disagree, or as functional_boxplot().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> c(5, 2, {0, 0, 1, 1, 2, 2, 3, 3, 30, 30});
/// std::println("{}", dm::fda::plot_functional_boxplot({0, 1}, c).subtitle_text()); // 5 curves; median curve 3; 1 outlier(s): 5
/// @endcode
/// @see functional_boxplot()
[[nodiscard]] graphics::RPlot plot_functional_boxplot(const std::vector<double>& grid, const linalg::DenseMatrix<double>& curves, double factor = 1.5);

} // namespace datamunge::fda
