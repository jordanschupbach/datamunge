#pragma once
/// @file coefficient_function_plots.hpp
/// @brief Coefficient functions with pointwise bands, for scalar-on-function regression or any
///        model whose estimate is a function on a grid.

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace datamunge::fda {

/// @brief A pointwise band around an estimated function.
struct FunctionBand {
  std::vector<double> lower;     ///< Lower band edge at each evaluation point.
  std::vector<double> upper;     ///< Upper band edge.
  double level{0.95};            ///< Nominal pointwise coverage.
  std::size_t replicates{0};     ///< Bootstrap refits that succeeded and were used.
  std::size_t failures{0};       ///< Refits that threw and were skipped.
};

/// @brief Pointwise percentile bootstrap band for any function-valued estimate.
///
/// Draws @p replicates resamples of the n subjects with replacement (SplitMix64 from @p seed),
/// calls @p refit with each resample's row indices, and takes the (1 − level)/2 and (1 + level)/2
/// quantiles (linear interpolation) at each evaluation point. Refits that throw (for example a
/// rank-deficient resample) are skipped and counted.
/// @param n Number of subjects.
/// @param refit Returns the estimated function at fixed evaluation points for the given rows.
/// @param replicates Bootstrap resamples drawn.
/// @param level Pointwise coverage in (0, 1).
/// @param seed Random seed.
/// @return The band.
/// @throws std::invalid_argument If n < 2, replicates < 10, level is outside (0, 1), refits disagree in length, or fewer than 10 refits succeed.
/// @par Example
/// @code
/// const auto b = dm::fda::bootstrap_function_band(5, [](const std::vector<std::size_t>& rows) {
///   return std::vector<double>{static_cast<double>(rows.size())}; }, 20);
/// std::println("{} {}", b.lower[0], b.replicates); // 5 20
/// @endcode
/// @par References
/// - B. Efron and R. J. Tibshirani (1993). An Introduction to the Bootstrap, ch. 13.
/// @see plot_coefficient_function()
[[nodiscard]] FunctionBand bootstrap_function_band(std::size_t n, const std::function<std::vector<double>(const std::vector<std::size_t>&)>& refit,
                                                   std::size_t replicates = 200, double level = 0.95, std::uint64_t seed = 1);

/// @brief Draws an estimated coefficient function with an optional pointwise band, an optional
///        known true function, and a zero line.
///
/// With a band, the subtitle reads "band excludes zero on P% of the domain: [a, b], …" (maximal
/// runs of evaluation points where lower > 0 or upper < 0, at most three listed), or "band
/// covers zero everywhere".
/// @param points Evaluation points, increasing.
/// @param estimate Estimated function at the points.
/// @param band Optional band (empty lower/upper for none).
/// @param truth Optional true function at the points (empty for none).
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument If lengths disagree or there are fewer than two points.
/// @par Example
/// @code
/// const dm::fda::FunctionBand b{{-1, 0.5, 0.2}, {1, 2, 3}};
/// std::println("{}", dm::fda::plot_coefficient_function({0, 1, 2}, {0, 1, 1}, b).subtitle_text()); // band excludes zero on 50% of the domain: [1, 2]
/// @endcode
/// @see bootstrap_function_band(), ScalarOnFunctionFit::coefficient_function()
[[nodiscard]] graphics::RPlot plot_coefficient_function(const std::vector<double>& points, const std::vector<double>& estimate, const FunctionBand& band = {},
                                                        const std::vector<double>& truth = {}, const std::string& title = "Coefficient function");

} // namespace datamunge::fda
