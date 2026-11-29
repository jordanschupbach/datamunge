#pragma once
/// @file rd_plots.hpp
/// @brief Regression-discontinuity figures: binned means with local polynomial fits, estimate
/// against bandwidth, and the density of the running variable around the cutoff.

#include <datamunge/causal/rdd.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <vector>

namespace datamunge::causal {

/// @brief Regression-discontinuity plot: binned outcome means with the local polynomial fits on
/// each side of the cutoff (left), and the estimate with its robust confidence interval against
/// the bandwidth (right).
///
/// The left panel bins each side of the running variable into `bins` equal-width bins and draws
/// the mean outcome per bin (grey), with the order-p kernel-weighted fits of
/// regression_discontinuity() drawn within the bandwidth on each side (blue) and the jump at the
/// cutoff marked in red. The right panel refits with fixed bandwidths h = s × ĥ for each scale s
/// (the bias bandwidth kept at least as large as h) and draws the conventional estimate and the
/// robust bias-corrected interval; the dashed line is zero.
/// @param outcome Outcome values.
/// @param running Running-variable values.
/// @param options Options passed to regression_discontinuity() (a sharp design).
/// @param bins Bins per side for the binned means.
/// @param scales Bandwidth multipliers for the sensitivity panel (empty: omit the panel).
/// @return A 1 × 2 layout (1 × 1 without scales).
/// @throws std::invalid_argument As regression_discontinuity(), or for zero bins or a nonpositive
///         scale.
/// @par Example
/// @code
/// std::vector<double> x, y;
/// for (int i = 0; i < 400; ++i) {
///     x.push_back(-1 + 2 * (i + 0.5) / 400);
///     y.push_back(x.back() + (x.back() >= 0) + 0.3 * std::sin(37.0 * i));
/// }
/// std::println("{}", dm::causal::plot_rd(y, x, {}, 10, {0.5, 1, 2}).panel_count()); // 2
/// @endcode
/// @par References
/// - S. Calonico, M. D. Cattaneo and R. Titiunik (2015). "Optimal data-driven regression
///   discontinuity plots". *Journal of the American Statistical Association* 110(512),
///   1753-1769. doi:10.1080/01621459.2015.1017578
/// - G. W. Imbens and T. Lemieux (2008). "Regression discontinuity designs: a guide to practice".
///   *Journal of Econometrics* 142(2), 615-635. doi:10.1016/j.jeconom.2007.05.001
/// @see regression_discontinuity(), plot_rd_density()
[[nodiscard]] graphics::RLayout plot_rd(const std::vector<double>& outcome, const std::vector<double>& running,
                                        const RdOptions& options = {}, std::size_t bins = 20,
                                        const std::vector<double>& scales = {0.5, 0.75, 1.0, 1.25, 1.5, 2.0});

/// @brief Running-variable density around the cutoff: the histogram used by McCrary's test, the
/// local linear density fits on each side within the bandwidth, and the test in the subtitle.
/// @param test Result of rd_density_test().
/// @param cutoff The cutoff used for the test.
/// @return The plot.
/// @throws std::invalid_argument If the test has no bins.
/// @par Example
/// @code
/// std::vector<double> x;
/// for (int i = 0; i < 2000; ++i) x.push_back(-1 + 2 * (i + 0.5) / 2000);
/// const auto p = dm::causal::plot_rd_density(dm::causal::rd_density_test(x));
/// std::println("{}", p.title_text()); // Running-variable density
/// @endcode
/// @par References
/// - J. McCrary (2008). "Manipulation of the running variable in the regression discontinuity
///   design: a density test". *Journal of Econometrics* 142(2), 698-714.
///   doi:10.1016/j.jeconom.2007.05.005
/// @see rd_density_test()
[[nodiscard]] graphics::RPlot plot_rd_density(const RdDensityTest& test, double cutoff = 0.0);

} // namespace datamunge::causal
