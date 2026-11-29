#pragma once
/// @file extreme_plots.hpp
/// @brief Extreme-value figures: GEV and GPD fit diagnostics with return-level plots, and
/// threshold-choice plots.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/gev.hpp>
#include <datamunge/stats/gpd.hpp>

#include <vector>

namespace datamunge::stats {

/// @brief GEV diagnostics: probability plot, quantile plot, return-level plot with profile
/// intervals, and the fitted density over a histogram of the maxima (Coles 2001, section 3.4).
///
/// The probability and quantile plots use plotting positions \f$i/(n+1)\f$ for the sorted
/// maxima. The return-level plot draws the fitted level \f$z_T\f$ against the return period on
/// a log10 axis, with the profile-likelihood interval of gev_return_level() (the Wald limit where
/// a profile limit is not found) and the maxima at their empirical return periods
/// \f$1/(1-i/(n+1))\f$. A straight curve corresponds to a Gumbel law, concave to a bounded
/// (\f$\xi<0\f$) tail and convex to a heavy (\f$\xi>0\f$) tail.
/// @param fit Output of fit_gev() on maxima.
/// @param maxima The block maxima that were fitted.
/// @param periods Return periods in blocks (each above 1).
/// @param confidence Interval level in (0, 1).
/// @return A 2 × 2 layout.
/// @throws std::invalid_argument For fewer than 5 maxima, a period of at most 1, or a level outside
///         (0, 1).
/// @par Example
/// @code
/// std::vector<double> x;
/// for (int i = 1; i <= 40; ++i) x.push_back(dm::stats::gev_quantile((i - 0.5) / 40, 10, 2, 0.1));
/// const auto fit = dm::stats::fit_gev(x);
/// std::println("{}", dm::stats::plot_gev_diagnostics(fit, x).panel_count()); // 4
/// @endcode
/// @par References
/// - S. Coles (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer,
///   sections 3.4 and 4.3.5. doi:10.1007/978-1-4471-3675-0
/// @see fit_gev(), gev_return_level(), plot_gpd_diagnostics()
[[nodiscard]] graphics::RLayout plot_gev_diagnostics(const GevFit& fit, const std::vector<double>& maxima,
                                                     const std::vector<double>& periods = {2, 5, 10, 20, 50, 100, 200, 500},
                                                     double confidence = 0.95);

/// @brief GPD diagnostics: probability and quantile plots of the excesses, the return-level plot
/// with profile intervals, and the fitted density over a histogram of the excesses.
///
/// The probability and quantile plots compare the sorted excesses \f$x-u\f$ with the fitted GPD
/// at positions \f$i/(k+1)\f$. The return-level plot draws gpd_return_level() against the
/// return period (in periods, log10 axis) with the profile-likelihood interval, and the
/// exceedances at their empirical return periods \f$(n+1)/(j\,m)\f$ for the j-th largest of n
/// observations with m observations per period.
/// @param fit Output of fit_gpd() on data.
/// @param data All observations that were thresholded.
/// @param per_period Observations per period (for example per year).
/// @param periods Return periods in periods.
/// @param confidence Interval level in (0, 1).
/// @param extremal_index Extremal index θ for return levels of dependent series.
/// @return A 2 × 2 layout.
/// @throws std::invalid_argument For fewer than 5 exceedances, a nonpositive per_period or period,
///         or a level outside (0, 1).
/// @par Example
/// @code
/// std::vector<double> x;
/// for (int i = 1; i <= 400; ++i) x.push_back(-std::log1p(-(i - 0.5) / 400));
/// const auto fit = dm::stats::fit_gpd(x, 1.0);
/// std::println("{}", dm::stats::plot_gpd_diagnostics(fit, x, 100).panel_count()); // 4
/// @endcode
/// @par References
/// - S. Coles (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer,
///   section 4.3.4. doi:10.1007/978-1-4471-3675-0
/// @see fit_gpd(), gpd_return_level(), plot_threshold_choice()
[[nodiscard]] graphics::RLayout plot_gpd_diagnostics(const GpdFit& fit, const std::vector<double>& data,
                                                     double per_period,
                                                     const std::vector<double>& periods = {1, 2, 5, 10, 20, 50, 100},
                                                     double confidence = 0.95, double extremal_index = 1.0);

/// @brief Threshold-choice plots: the mean residual life plot and the parameter-stability plots
/// of the GPD shape and modified scale against the threshold, each with its intervals.
///
/// Above a threshold where the GPD is adequate, the mean excess is linear in the threshold, and
/// the shape and modified scale \f$\sigma^*=\sigma_u-\xi u\f$ are constant up to sampling error;
/// the lowest such threshold balances bias against variance. Rows with a NaN shape (too few
/// exceedances) are left out of the stability panels.
/// @param diagnostics Output of threshold_diagnostics() over increasing thresholds.
/// @return A 1 × 3 layout.
/// @throws std::invalid_argument For fewer than two rows.
/// @par Example
/// @code
/// std::vector<double> x;
/// for (int i = 1; i <= 2000; ++i) x.push_back(-std::log1p(-(i - 0.5) / 2000));
/// const auto d = dm::stats::threshold_diagnostics(x, {0.5, 1, 1.5, 2, 2.5});
/// std::println("{}", dm::stats::plot_threshold_choice(d).panel_count()); // 3
/// @endcode
/// @par References
/// - S. Coles (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer,
///   section 4.3.1. doi:10.1007/978-1-4471-3675-0
/// - A. C. Davison and R. L. Smith (1990). "Models for exceedances over high thresholds".
///   *Journal of the Royal Statistical Society B* 52(3), 393-442.
///   doi:10.1111/j.2517-6161.1990.tb01796.x
/// @see threshold_diagnostics(), plot_gpd_diagnostics()
[[nodiscard]] graphics::RLayout plot_threshold_choice(const std::vector<ThresholdDiagnostic>& diagnostics);

} // namespace datamunge::stats
