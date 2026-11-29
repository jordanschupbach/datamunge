#pragma once
/// @file simulation_plots.hpp
/// @brief Monte Carlo summaries: running means with error bands and replicated outcome
///        distributions.
#include <datamunge/plot/plot.hpp>

#include <optional>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Running mean of a sequence and its standard error after each draw.
struct RunningMean {
  std::vector<double> n;     ///< Draw count 1, 2, …
  std::vector<double> mean;  ///< Mean of the first n draws.
  std::vector<double> se;    ///< Sample standard deviation of the first n draws over √n; 0 at n = 1.
};

/// @brief Computes the running mean and standard error of a sequence with Welford's update.
/// @param values Draws, in order.
/// @return One entry per draw.
/// @throws std::invalid_argument If @p values is empty or contains a non-finite value.
/// @par Example
/// @code
/// const auto r = dm::stats::running_mean({1, 3, 5});
/// std::println("{} {:.4f}", r.mean.back(), r.se.back()); // 3 1.1547
/// @endcode
/// @see plot_running_mean()
[[nodiscard]] RunningMean running_mean(const std::vector<double>& values);

/// @brief One named sequence of Monte Carlo draws.
struct SimulationSeries {
  std::string name;            ///< Legend label.
  std::vector<double> values;  ///< Draws in order (running mean) or one value per replicate.
};

/// @brief Options for plot_running_mean().
struct RunningMeanPlotOptions {
  std::optional<double> truth;          ///< Optional true value, drawn as a horizontal line.
  double z{1.96};                       ///< Band half-width in standard errors.
  std::size_t burn_in{30};              ///< Bands start at this draw count (the early standard errors are unreliable).
  bool log_x{true};                     ///< Draw count on a log scale.
  std::string value_label{"estimate"};  ///< y-axis label.
  std::string title{"Running mean"};    ///< Plot title.
};

/// @brief Draws the running mean of each series with a ±z standard-error band.
/// @param series One or more sequences of draws.
/// @param options Truth, band width, burn-in, axis and labels.
/// @return The plot. The subtitle gives each series' final mean ± standard error and, with a
///         truth, the share of draw counts from the burn-in on at which the band contains it
///         (numbers to four significant digits).
/// @throws std::invalid_argument If @p series is empty, a series is shorter than the burn-in or
///         not finite, or @p z is not positive.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_running_mean({{"x", {1, 3, 5}}}, {.burn_in = 2});
/// std::println("{}", p.subtitle_text()); // final: x 3 ± 1.2
/// @endcode
/// @par References
/// - C. P. Robert and G. Casella (2004). Monte Carlo Statistical Methods, 2nd ed. Springer, §3.2 and §4.1 (monitoring convergence of averages).
/// @see running_mean(), plot_replicates()
[[nodiscard]] graphics::RPlot plot_running_mean(const std::vector<SimulationSeries>& series, const RunningMeanPlotOptions& options = {});

/// @brief Options for plot_replicates().
struct ReplicatePlotOptions {
  std::optional<double> truth;          ///< Optional true value, drawn as a vertical line.
  std::size_t bins{30};                 ///< Histogram bins over the common range.
  bool normal_fit{true};                ///< Overlay the normal density with each series' mean and sd.
  std::string value_label{"outcome"};   ///< x-axis label.
  std::string title{"Replicated outcomes"};  ///< Plot title.
};

/// @brief Draws the distribution of an outcome over independent replications: a density
///        histogram per series (outlined, lightly filled), an optional normal fit and the truth.
/// @param series One or more sets of replicate outcomes.
/// @param options Truth, bins, normal overlay and labels.
/// @return The plot. The subtitle gives each series' mean, standard deviation and, with a truth,
///         its bias and root mean squared error.
/// @throws std::invalid_argument If @p series is empty, a series has fewer than two values or a
///         non-finite value, or @p bins < 2.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_replicates({{"a", {1, 2, 3}}}, {.truth = 2.5});
/// std::println("{}", p.subtitle_text()); // a: mean 2, sd 1, bias -0.5, RMSE 0.9574
/// @endcode
/// @see plot_running_mean()
[[nodiscard]] graphics::RPlot plot_replicates(const std::vector<SimulationSeries>& series, const ReplicatePlotOptions& options = {});

}  // namespace datamunge::stats
