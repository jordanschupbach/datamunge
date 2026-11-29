#pragma once
/// @file sprt_plots.hpp
/// @brief Sequential probability ratio plot: cumulative log-likelihood-ratio paths with Wald's
/// decision boundaries.

#include <datamunge/plot/plot.hpp>

#include <vector>

namespace datamunge::stats {

/// @brief Sequential probability ratio plot: the cumulative log likelihood ratio of each path
/// against the number of observations, with Wald's boundaries for errors α and β.
///
/// The boundaries are those of SequentialProbabilityRatioTest. Each path is drawn until it first
/// reaches a boundary, where it is marked (red at the upper boundary, accept H1; blue at the lower,
/// accept H0). The first path is drawn in black and the rest in light grey, so that one observed
/// sequence can be shown against simulated ones. The subtitle summarizes the decisions over all
/// paths and the mean number of observations used by those that stopped.
/// @param alpha Type I error in (0, 1).
/// @param beta Type II error in (0, 1), with α + β < 1.
/// @param increments Log likelihood ratio increments, one vector per path.
/// @return The plot.
/// @throws std::invalid_argument As SequentialProbabilityRatioTest, for no paths, or for a NaN
///         increment.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_sprt(0.05, 0.2, {{0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4}});
/// std::println("{}", p.subtitle_text()); // 1 of 1 accept H1 (mean 7 observations), 0 accept H0, 0 undecided
/// @endcode
/// @par References
/// - A. Wald (1945). "Sequential tests of statistical hypotheses". *Annals of Mathematical
///   Statistics* 16(2), 117-186. doi:10.1214/aoms/1177731118
/// @see SequentialProbabilityRatioTest
[[nodiscard]] graphics::RPlot plot_sprt(double alpha, double beta, const std::vector<std::vector<double>>& increments);

} // namespace datamunge::stats
