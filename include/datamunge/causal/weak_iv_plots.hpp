#pragma once
/// @file weak_iv_plots.hpp
/// @brief Instrument-strength figure: the first stage and the Anderson–Rubin p-value function
/// against the conventional 2SLS interval.

#include <datamunge/causal/weak_iv.hpp>
#include <datamunge/plot/plot.hpp>

#include <vector>

namespace datamunge::causal {

/// @brief Instrument-strength plot: the first stage (left) and the Anderson–Rubin p-value as a
/// function of the hypothesised coefficient, with the robust confidence set and the 2SLS Wald
/// interval (right).
///
/// The left panel plots the endogenous regressor against its first-stage fit from the excluded
/// instruments, both after partialling out the controls, with the first-stage F in the subtitle.
/// With strong instruments the fit spreads widely relative to the scatter about the 45° line;
/// with weak ones the points form a vertical cloud. The right panel evaluates the AR p-value of
/// weak_iv_inference() at each β₀ on the grid; the AR confidence set is every β₀ with p-value
/// above α. Bars above the curve show the AR set (blue, arrows where it extends past the grid)
/// and the 2SLS Wald interval (red) with the 2SLS estimate.
/// @param outcome Outcome y.
/// @param endogenous Endogenous regressor d.
/// @param instruments n × L excluded instruments.
/// @param controls n × p exogenous controls (an intercept is added when options.intercept).
/// @param options Level and intercept; options.null_value is ignored.
/// @param beta_grid Values of β₀ (empty: 201 points over the 2SLS estimate ± max(8 SE, 1)).
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument As weak_iv_inference(), or for a grid with fewer than two
///         points.
/// @par Example
/// @code
/// std::vector<double> y, d;
/// dm::linalg::DenseMatrix<double> z(100, 1);
/// for (int i = 0; i < 100; ++i) {
///     z(i, 0) = std::sin(1.7 * i);
///     d.push_back(z(i, 0) + 0.5 * std::cos(2.3 * i));
///     y.push_back(2 * d.back() + 0.5 * std::sin(3.1 * i));
/// }
/// std::println("{}", dm::causal::plot_weak_iv(y, d, z).panel_count()); // 2
/// @endcode
/// @par References
/// - T. W. Anderson and H. Rubin (1949). "Estimation of the parameters of a single equation in a
///   complete system of stochastic equations". *Annals of Mathematical Statistics* 20(1),
///   46-63. doi:10.1214/aoms/1177730090
/// - I. Andrews, J. H. Stock and L. Sun (2019). "Weak instruments in instrumental variables
///   regression: theory and practice". *Annual Review of Economics* 11, 727-753.
///   doi:10.1146/annurev-economics-080218-025643
/// @see weak_iv_inference()
[[nodiscard]] graphics::RLayout plot_weak_iv(const std::vector<double>& outcome, const std::vector<double>& endogenous,
                                             const linalg::DenseMatrix<double>& instruments,
                                             const linalg::DenseMatrix<double>& controls = {},
                                             const WeakIvOptions& options = {},
                                             const std::vector<double>& beta_grid = {});

} // namespace datamunge::causal
