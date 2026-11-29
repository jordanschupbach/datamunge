#pragma once
/// @file multiple_comparison_plots.hpp
/// @brief Simultaneous confidence intervals for multiple comparisons, drawn as TukeyHSD::plot()
/// draws them: Dunnett, Games–Howell, Dunn and any user-supplied family.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/anova_test.hpp>
#include <datamunge/stats/dunnett.hpp>

#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief One comparison of a family with its simultaneous interval.
/// @par Example
/// @code
/// const dm::stats::SimultaneousInterval c{"b - a", 1.0, 0.2, 1.8, 0.01};
/// std::println("{}", c.label); // b - a
/// @endcode
/// @see plot_simultaneous_intervals()
struct SimultaneousInterval {
    std::string label;  ///< Comparison label, such as "b - a".
    double estimate{};  ///< Point estimate.
    double lower{};     ///< Lower simultaneous limit (may be −∞ for a one-sided family).
    double upper{};     ///< Upper simultaneous limit (may be +∞).
    double p_adjusted{}; ///< Multiplicity-adjusted p-value.
};

/// @brief Draws a family of simultaneous intervals, one row per comparison (first on top), with a
/// line at zero; comparisons with adjusted p below 1 − confidence are drawn in red, and the
/// subtitle counts them.
///
/// Infinite limits of one-sided intervals are drawn to the plot edge with an open end. The left
/// margin widens to fit the labels.
/// @param intervals The comparisons.
/// @param confidence Family-wise level of the intervals.
/// @param title Plot title.
/// @param x_label Label of the difference axis.
/// @return The plot.
/// @throws std::invalid_argument For no intervals, a level outside (0, 1), or a NaN estimate.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_simultaneous_intervals({{"b - a", 1, 0.2, 1.8, 0.01}, {"c - a", 0.3, -0.5, 1.1, 0.6}});
/// std::println("{}", p.subtitle_text()); // red: 1 of 2 exclude 0 (95% family-wise)
/// @endcode
/// @par References
/// - J. W. Tukey (1953). *The Problem of Multiple Comparisons*. Unpublished manuscript,
///   Princeton University; reprinted in *The Collected Works of John W. Tukey* VIII (1994).
/// - T. Hothorn, F. Bretz and P. Westfall (2008). "Simultaneous inference in general parametric
///   models". *Biometrical Journal* 50(3), 346-363. doi:10.1002/bimj.200810425
/// @see TukeyHSD::plot(), plot_dunnett(), plot_games_howell(), plot_dunn()
[[nodiscard]] graphics::RPlot plot_simultaneous_intervals(const std::vector<SimultaneousInterval>& intervals,
                                                          double confidence = 0.95,
                                                          const std::string& title = "Simultaneous intervals",
                                                          const std::string& x_label = "Difference");

/// @brief Dunnett many-to-one intervals: each treatment minus the control.
/// @param result Output of dunnett_test().
/// @param names Group names (empty: "1", "2", …), including the control.
/// @param control Index of the control group used in the test.
/// @param confidence Level used in the test.
/// @return The plot.
/// @throws std::invalid_argument For a names size smaller than the largest group index.
/// @par Example
/// @code
/// const auto r = dm::stats::dunnett_test({{1, 2, 3}, {4, 5, 6}, {2, 3, 4}});
/// std::println("{}", dm::stats::plot_dunnett(r).title_text()); // Dunnett comparisons with control
/// @endcode
/// @par References
/// - C. W. Dunnett (1955). "A multiple comparison procedure for comparing several treatments
///   with a control". *Journal of the American Statistical Association* 50(272), 1096-1121.
///   doi:10.1080/01621459.1955.10501294
/// @see dunnett_test(), plot_simultaneous_intervals()
[[nodiscard]] graphics::RPlot plot_dunnett(const DunnettResult& result, const std::vector<std::string>& names = {},
                                           std::size_t control = 0, double confidence = 0.95);

/// @brief Games–Howell intervals for all pairs of means under unequal variances.
/// @param comparisons Output of games_howell().
/// @param names Group names (empty: "1", "2", …).
/// @param confidence Level used in games_howell().
/// @return The plot.
/// @throws std::invalid_argument For too few names.
/// @par Example
/// @code
/// const auto g = dm::stats::games_howell({1, 2, 3, 4, 6, 9, 2, 3, 5}, {3, 3, 3});
/// std::println("{}", dm::stats::plot_games_howell(g).title_text()); // Games-Howell comparisons
/// @endcode
/// @par References
/// - P. A. Games and J. F. Howell (1976). "Pairwise multiple comparison procedures with unequal
///   n's and/or variances: a Monte Carlo study". *Journal of Educational Statistics* 1(2),
///   113-125. doi:10.3102/10769986001002113
/// @see games_howell(), plot_simultaneous_intervals()
[[nodiscard]] graphics::RPlot plot_games_howell(const std::vector<GamesHowellComparison>& comparisons,
                                                const std::vector<std::string>& names = {}, double confidence = 0.95);

/// @brief Dunn's rank comparisons as Bonferroni simultaneous intervals for the differences in
/// pooled mean ranks, with dunn_test() adjusted p-values for the colouring.
///
/// The standard error of a mean-rank difference is
/// \f$\sqrt{\bigl(N(N+1)/12-\sum(t^3-t)/(12(N-1))\bigr)(1/n_i+1/n_j)}\f$ with the tie sizes t, as
/// in dunn_test(); the intervals use the Bonferroni critical value \f$z_{1-\alpha/(2m)}\f$ for m
/// pairs, so they are simultaneous whatever adjustment colours the rows.
/// @param values Observations, group by group.
/// @param group_sizes Size of each group.
/// @param names Group names (empty: "1", "2", …).
/// @param confidence Family-wise level.
/// @param adjustment Adjustment of the p-values passed to dunn_test().
/// @return The plot.
/// @throws std::invalid_argument As dunn_test(), or for too few names.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_dunn({1, 2, 3, 4, 6, 9, 2, 3, 5}, {3, 3, 3});
/// std::println("{}", p.title_text()); // Dunn rank comparisons
/// @endcode
/// @par References
/// - O. J. Dunn (1964). "Multiple comparisons using rank sums". *Technometrics* 6(3), 241-252.
///   doi:10.1080/00401706.1964.10490181
/// @see dunn_test(), plot_simultaneous_intervals()
[[nodiscard]] graphics::RPlot plot_dunn(const std::vector<double>& values, const std::vector<std::size_t>& group_sizes,
                                        const std::vector<std::string>& names = {}, double confidence = 0.95,
                                        PAdjustMethod adjustment = PAdjustMethod::Holm);

} // namespace datamunge::stats
