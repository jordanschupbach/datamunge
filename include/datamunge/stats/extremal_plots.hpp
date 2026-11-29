#pragma once
/// @file extremal_plots.hpp
/// @brief Cluster plot of declustered exceedances and the extremal index against the threshold.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/extremal_index.hpp>

#include <cstddef>
#include <limits>
#include <vector>

namespace datamunge::stats {

/// @brief Cluster plot: a stretch of the series with the threshold, its exceedances coloured by
/// runs-declustered cluster, and each cluster maximum ringed.
///
/// Clusters come from decluster() over the whole series: a gap of more than `run_length` time
/// steps between exceedances starts a new cluster. Consecutive clusters alternate between blue
/// and red so that their boundaries are visible, and a light band spans each cluster from its
/// first to its last exceedance. The subtitle counts exceedances and clusters in the drawn window
/// and in the whole series; the ratio clusters / exceedances over the whole series is the runs
/// estimate of the extremal index.
/// @param data Series in time order.
/// @param threshold Threshold u.
/// @param run_length Run length r (at least 1).
/// @param first First time index drawn.
/// @param last One past the last time index drawn (clamped to the series length).
/// @return The plot, with time indices on the x axis.
/// @throws std::invalid_argument As decluster(), or for an empty window.
/// @par Example
/// @code
/// const std::vector<double> x{0, 3, 4, 0, 0, 0, 5, 0, 2};
/// const auto p = dm::stats::plot_clusters(x, 1, 1);
/// std::println("{}", p.subtitle_text()); // u = 1, r = 1: 4 exceedances in 3 clusters (whole series: 4 in 3)
/// @endcode
/// @par References
/// - S. Coles (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer,
///   section 5.3. doi:10.1007/978-1-4471-3675-0
/// - C. A. T. Ferro and J. Segers (2003). "Inference for clusters of extreme values". *Journal of
///   the Royal Statistical Society B* 65(2), 545-556. doi:10.1111/1467-9868.00401
/// @see decluster(), extremal_index(), plot_extremal_index()
[[nodiscard]] graphics::RPlot plot_clusters(const std::vector<double>& data, double threshold, std::size_t run_length,
                                            std::size_t first = 0,
                                            std::size_t last = std::numeric_limits<std::size_t>::max());

/// @brief Extremal index against the threshold: the estimate of extremal_index() at each
/// threshold, with its cluster-bootstrap interval when `options.bootstrap` is positive.
///
/// The extremal index θ is the reciprocal of the limiting mean cluster size; θ = 1 means no
/// clustering of extremes. Estimates usually rise towards their limit as the threshold grows,
/// while the intervals widen.
/// @param data Series in time order.
/// @param thresholds Increasing thresholds.
/// @param options Estimator options; the bootstrap seed is reused at each threshold.
/// @return The plot.
/// @throws std::invalid_argument As extremal_index(), or for fewer than two thresholds.
/// @par Example
/// @code
/// std::vector<double> x;
/// for (int i = 0; i < 400; ++i) x.push_back(std::fmod(i * 0.618034, 1.0));
/// const auto p = dm::stats::plot_extremal_index(x, {0.8, 0.9, 0.95});
/// std::println("{}", p.title_text()); // Extremal index against threshold
/// @endcode
/// @par References
/// - C. A. T. Ferro and J. Segers (2003). "Inference for clusters of extreme values". *Journal of
///   the Royal Statistical Society B* 65(2), 545-556. doi:10.1111/1467-9868.00401
/// @see extremal_index(), plot_clusters()
[[nodiscard]] graphics::RPlot plot_extremal_index(const std::vector<double>& data, const std::vector<double>& thresholds,
                                                  const ExtremalIndexOptions& options = {});

} // namespace datamunge::stats
