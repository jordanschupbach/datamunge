#pragma once
/// @file network_meta_plots.hpp
/// @brief Network meta-analysis figures: the treatment network, a league table heatmap and
/// cumulative ranking (SUCRA) curves.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/network_meta_analysis.hpp>

#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Network graph: treatments on a circle, an edge for each directly compared pair with
/// width proportional to the number of studies comparing it (labelled), and node size
/// proportional to the number of studies including the treatment.
///
/// A multi-arm study counts towards every pair of its arms.
/// @param studies The studies passed to network_meta_analysis().
/// @param names Treatment names (empty: "T1", …); their number sets the number of treatments.
/// @return The plot.
/// @throws std::invalid_argument For no studies, or a treatment index without a name.
/// @par Example
/// @code
/// const std::vector<dm::stats::NetworkStudy> s{
///     dm::stats::network_study_from_arms({0, 1}, {0.0, 0.2}, {0.1, 0.1}),
///     dm::stats::network_study_from_arms({1, 2}, {0.0, 0.3}, {0.1, 0.1})};
/// std::println("{}", dm::stats::plot_network(s, {"A", "B", "C"}).subtitle_text()); // 3 treatments, 2 studies, 2 direct comparisons
/// @endcode
/// @par References
/// - G. Salanti, A. E. Ades and J. P. A. Ioannidis (2011). "Graphical methods and numerical
///   summaries for presenting results from multiple-treatment meta-analysis". *Journal of
///   Clinical Epidemiology* 64(2), 163-171. doi:10.1016/j.jclinepi.2010.03.016
/// @see network_meta_analysis(), plot_league()
[[nodiscard]] graphics::RPlot plot_network(const std::vector<NetworkStudy>& studies,
                                           const std::vector<std::string>& names);

/// @brief League heatmap: cell (row i, column j) shows the effect of treatment i versus j with
/// its confidence interval, coloured blue when it favours the row and red when it favours the
/// column, with full colour only when the interval excludes no effect.
///
/// Treatments are ordered by P-score (best first) and named on the diagonal. With `ratio_scale`
/// the effects are log ratios and the cells show ratios.
/// @param estimates Common- or random-effects estimates from network_meta_analysis().
/// @param names Treatment names (empty: "T1", …).
/// @param ratio_scale Show ratios.
/// @param larger_is_better Whether a positive effect favours the row treatment (sets the colour).
/// @return The plot.
/// @throws std::invalid_argument For a name count that differs from the number of treatments.
/// @par Example
/// @code
/// dm::stats::NetworkEstimates e;
/// e.estimate = dm::linalg::DenseMatrix<double>(2, 2, {0, 1, -1, 0});
/// e.lower = dm::linalg::DenseMatrix<double>(2, 2, {0, 0.5, -1.5, 0});
/// e.upper = dm::linalg::DenseMatrix<double>(2, 2, {0, 1.5, -0.5, 0});
/// e.p_scores = {1.0, 0.0};
/// std::println("{}", dm::stats::plot_league(e, {"A", "B"}).title_text()); // League table
/// @endcode
/// @par References
/// - G. Salanti, A. E. Ades and J. P. A. Ioannidis (2011), as plot_network().
/// @see network_meta_analysis(), plot_network_ranking()
[[nodiscard]] graphics::RPlot plot_league(const NetworkEstimates& estimates, const std::vector<std::string>& names = {},
                                          bool ratio_scale = false, bool larger_is_better = true);

/// @brief Cumulative ranking curves: for each treatment, the probability of being among the best
/// r treatments against r, with SUCRA (the area under the curve, rescaled) in the legend.
/// @param ranking Output of network_rankings().
/// @param names Treatment names (empty: "T1", …).
/// @return The plot.
/// @throws std::invalid_argument For a name count that differs from the number of treatments.
/// @par Example
/// @code
/// dm::stats::NetworkEstimates e;
/// e.estimate = dm::linalg::DenseMatrix<double>(2, 2, {0, 1, -1, 0});
/// e.standard_error = dm::linalg::DenseMatrix<double>(2, 2, {0, 1, 1, 0});
/// const auto p = dm::stats::plot_network_ranking(dm::stats::network_rankings(e), {"A", "B"});
/// std::println("{}", p.title_text()); // Cumulative ranking
/// @endcode
/// @par References
/// - G. Salanti, A. E. Ades and J. P. A. Ioannidis (2011), as plot_network().
/// @see network_rankings()
[[nodiscard]] graphics::RPlot plot_network_ranking(const NetworkRanking& ranking,
                                                   const std::vector<std::string>& names = {});

} // namespace datamunge::stats
