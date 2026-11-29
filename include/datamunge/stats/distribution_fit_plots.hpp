#pragma once
/// @file distribution_fit_plots.hpp
/// @brief Goodness-of-fit panel for any fitted continuous law: density over a histogram, QQ, PP
/// and CDF comparison plots.

#include <datamunge/plot/plot.hpp>

#include <functional>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief A fitted continuous distribution given by its density, distribution function and
/// quantile function.
/// @par Example
/// @code
/// const dm::stats::ContinuousLaw law{
///     [](double x) { return std::exp(-x); }, [](double x) { return 1 - std::exp(-x); },
///     [](double p) { return -std::log1p(-p); }};
/// std::println("{:.3f}", law.quantile(0.5)); // 0.693
/// @endcode
/// @see plot_distribution_fit()
struct ContinuousLaw {
    std::function<double(double)> pdf;      ///< Density.
    std::function<double(double)> cdf;      ///< Distribution function.
    std::function<double(double)> quantile; ///< Quantile function on (0, 1).
};

/// @brief Distribution-fit panel: the fitted density over a histogram of the data (top left), a
/// QQ plot (top right), a PP plot (bottom left) and the empirical against the fitted CDF (bottom
/// right).
///
/// The QQ plot compares the sorted data with the fitted quantiles at plotting positions
/// \f$(i-1/2)/n\f$ and shows misfit in the tails; the PP plot compares the fitted CDF at the
/// sorted data with the same positions and shows misfit in the centre. The CDF panel gives the
/// Kolmogorov–Smirnov distance \f$D=\sup_x|F_n(x)-F(x)|\f$; with estimated parameters, the usual
/// KS p-value is not valid, so none is shown.
/// @param data Observations (at least 5, finite).
/// @param law Fitted law.
/// @param name Name of the law for the titles.
/// @param bins Histogram bins (0: Sturges' rule).
/// @return A 2 × 2 layout.
/// @throws std::invalid_argument For fewer than 5 or nonfinite observations, or a law missing a
///         function.
/// @par Example
/// @code
/// std::vector<double> x;
/// for (int i = 1; i <= 50; ++i) x.push_back(-std::log1p(-(i - 0.5) / 50));
/// const dm::stats::ContinuousLaw law{
///     [](double v) { return std::exp(-v); }, [](double v) { return 1 - std::exp(-v); },
///     [](double p) { return -std::log1p(-p); }};
/// std::println("{}", dm::stats::plot_distribution_fit(x, law, "exponential").panel_count()); // 4
/// @endcode
/// @par References
/// - M. B. Wilk and R. Gnanadesikan (1968). "Probability plotting methods for the analysis of
///   data". *Biometrika* 55(1), 1-17. doi:10.1093/biomet/55.1.1
/// - M. L. Delignette-Muller and C. Dutang (2015). "fitdistrplus: an R package for fitting
///   distributions". *Journal of Statistical Software* 64(4), 1-34. doi:10.18637/jss.v064.i04
/// @see ContinuousLaw
[[nodiscard]] graphics::RLayout plot_distribution_fit(const std::vector<double>& data, const ContinuousLaw& law,
                                                      const std::string& name = "fitted law", std::size_t bins = 0);

} // namespace datamunge::stats
