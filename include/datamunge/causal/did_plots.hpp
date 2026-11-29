#pragma once
/// @file did_plots.hpp
/// @brief Difference-in-differences figures: event-study coefficients and group mean trends
/// with their counterfactual paths.

#include <datamunge/causal/staggered_did.hpp>
#include <datamunge/plot/plot.hpp>

#include <vector>

namespace datamunge::causal {

/// @brief Event-study plot: dynamic effects by event time with pointwise confidence intervals,
/// pre-adoption coefficients drawn in grey and post-adoption ones in blue.
///
/// The pre-adoption coefficients are the placebo check of parallel trends: under parallel trends
/// (and no anticipation) they are zero. The subtitle counts pre-adoption intervals that exclude
/// zero and gives the average post-adoption effect with its interval. Optional true effects (for
/// simulations) are drawn as a red line.
/// @param result Output of staggered_did().
/// @param truth True effect at each event-study key, in result.event_study order (empty: none).
/// @return The plot.
/// @throws std::invalid_argument If the event study is empty or truth has the wrong length.
/// @par Example
/// @code
/// dm::causal::StaggeredDid r;
/// r.event_study = {{-2, 0.1, 0.1, -0.1, 0.3}, {-1, -0.05, 0.1, -0.25, 0.15}, {0, 1.0, 0.1, 0.8, 1.2}};
/// r.dynamic_overall = {0, 1.0, 0.1, 0.8, 1.2};
/// std::println("{}", dm::causal::plot_event_study(r).subtitle_text()); // pre-adoption: 0 of 2 intervals exclude 0; mean post effect 1 [0.8, 1.2]
/// @endcode
/// @par References
/// - B. Callaway and P. H. C. Sant'Anna (2021). "Difference-in-differences with multiple time
///   periods". *Journal of Econometrics* 225(2), 200-230. doi:10.1016/j.jeconom.2020.12.001
/// - J. Roth (2022). "Pretest with caution: event-study estimates after testing for parallel
///   trends". *American Economic Review: Insights* 4(3), 305-322. doi:10.1257/aeri.20210236
/// @see staggered_did(), plot_did_trends()
[[nodiscard]] graphics::RPlot plot_event_study(const StaggeredDid& result, const std::vector<double>& truth = {});

/// @brief Difference-in-differences trend plot: the mean outcome by period of each adoption
/// cohort and of the never-treated units, with each cohort's counterfactual path after adoption.
///
/// The counterfactual for cohort g at period t ≥ g is its mean at g − 1 plus the change in the
/// never-treated mean from g − 1 to t, which is what the parallel-trends assumption predicts
/// without treatment; the gap between a cohort's solid line and its dashed counterfactual is its
/// ATT(g, t) against never-treated units. Vertical lines mark adoption periods.
/// @param unit Unit identifier of each row.
/// @param period Period of each row.
/// @param cohort First treated period of the row's unit (0 for never treated).
/// @param outcome Outcome of each row.
/// @return The plot.
/// @throws std::invalid_argument If the lengths differ or there are no never-treated units.
/// @par Example
/// @code
/// const std::vector<double> unit{0, 0, 1, 1}, period{1, 2, 1, 2}, cohort{2, 2, 0, 0}, y{1, 3, 1, 1.5};
/// const auto p = dm::causal::plot_did_trends(unit, period, cohort, y);
/// std::println("{}", p.subtitle_text()); // dashed: counterfactual under parallel trends with never-treated units
/// @endcode
/// @par References
/// - J. D. Angrist and J.-S. Pischke (2009). *Mostly Harmless Econometrics*. Princeton
///   University Press, chapter 5.
/// @see staggered_did(), plot_event_study()
[[nodiscard]] graphics::RPlot plot_did_trends(const std::vector<double>& unit, const std::vector<double>& period,
                                              const std::vector<double>& cohort, const std::vector<double>& outcome);

} // namespace datamunge::causal
