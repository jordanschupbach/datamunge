#pragma once
/// @file tail_index_plots.hpp
/// @brief Tail-index plot: Hill, Pickands and moment estimates against the number of upper order
/// statistics, with confidence bands.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/tail_index.hpp>

#include <limits>
#include <vector>

namespace datamunge::stats {

/// @brief Tail-index plot: the extreme value index estimated from the k largest observations for
/// each k from k_min to k_max, for each method, with pointwise confidence bands.
///
/// Each method's path comes from tail_index_path(); Pickands needs 4k ≤ n and is drawn up to
/// k = n/4. A region of k where the paths are flat and agree is the usual basis for choosing k:
/// small k gives high variance, large k gives bias from observations outside the tail. The bands
/// ignore that bias. A dashed reference value (for simulations) can be drawn.
/// @param data Observations (positive for Hill and moment).
/// @param k_min Smallest k (at least 2).
/// @param k_max Largest k (less than the sample size).
/// @param methods Methods to draw.
/// @param confidence Band level in (0, 1).
/// @param reference Reference value of ξ (NaN: none).
/// @return The plot.
/// @throws std::invalid_argument As tail_index_path(), or for no methods.
/// @par Example
/// @code
/// std::vector<double> x;
/// for (int i = 1; i <= 400; ++i) x.push_back(std::pow(1 - (i - 0.5) / 400, -0.5));
/// const auto p = dm::stats::plot_tail_index(x, 10, 150);
/// std::println("{}", p.title_text()); // Extreme value index against k
/// @endcode
/// @par References
/// - J. Beirlant, Y. Goegebeur, J. Segers and J. Teugels (2004). *Statistics of Extremes: Theory
///   and Applications*. Wiley, chapters 4-5. doi:10.1002/0470012382
/// - S. I. Resnick (2007). *Heavy-Tail Phenomena*. Springer, section 4.4.
///   doi:10.1007/978-0-387-45024-7
/// @see tail_index_path(), weissman_quantile()
[[nodiscard]] graphics::RPlot plot_tail_index(const std::vector<double>& data, std::size_t k_min, std::size_t k_max,
                                              const std::vector<TailIndexMethod>& methods = {TailIndexMethod::hill,
                                                                                             TailIndexMethod::moment,
                                                                                             TailIndexMethod::pickands},
                                              double confidence = 0.95,
                                              double reference = std::numeric_limits<double>::quiet_NaN());

} // namespace datamunge::stats
