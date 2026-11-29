#pragma once
/// @file equivalence_plots.hpp
/// @brief Equivalence plot: confidence intervals against the equivalence margins.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/equivalence.hpp>

#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief One interval for an equivalence plot.
/// @par Example
/// @code
/// const dm::stats::EquivalenceInterval e{"study 1", 0.02, -0.08, 0.12};
/// std::println("{}", e.label); // study 1
/// @endcode
/// @see plot_equivalence()
struct EquivalenceInterval {
    std::string label;  ///< Row label.
    double estimate{};  ///< Point estimate.
    double lower{};     ///< Lower limit of the 100(1 − 2α)% interval.
    double upper{};     ///< Upper limit.
};

/// @brief Equivalence plot: one 100(1 − 2α)% interval per row against the shaded equivalence
/// region between the margins, coloured by the TOST conclusion.
///
/// An interval inside the margins shows equivalence (both one-sided tests reject; blue); one
/// entirely outside shows non-equivalence (red); one that straddles a margin is inconclusive
/// (grey). The zero (or ratio 1) line separates statistically different from not different, so a
/// row can be both equivalent and different (a small but nonzero effect). With `ratio_scale`, all
/// values (on the log scale) are exponentiated and the axis shows ratios, as in bioequivalence.
/// @param intervals The intervals, drawn from the top.
/// @param lower_margin Lower margin Δ_L.
/// @param upper_margin Upper margin Δ_U > Δ_L.
/// @param ratio_scale Exponentiate values and margins for display.
/// @param x_label Axis label (empty: "Difference" or "Ratio").
/// @return The plot.
/// @throws std::invalid_argument For no intervals, margins not increasing, or a reversed interval.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_equivalence({{"a", 0.02, -0.08, 0.12}, {"b", 0.3, 0.1, 0.5}}, -0.2, 0.2);
/// std::println("{}", p.subtitle_text()); // 1 equivalent, 1 inconclusive, 0 not equivalent
/// @endcode
/// @par References
/// - D. J. Schuirmann (1987). "A comparison of the two one-sided tests procedure and the power
///   approach for assessing the equivalence of average bioavailability". *Journal of
///   Pharmacokinetics and Biopharmaceutics* 15(6), 657-680. doi:10.1007/BF01068419
/// - D. Lakens (2017). "Equivalence tests: a practical primer for t tests, correlations, and
///   meta-analyses". *Social Psychological and Personality Science* 8(4), 355-362.
///   doi:10.1177/1948550617697177
/// @see tost_mean(), tost_mean_difference(), plot_equivalence(const TostResult&, const TostOptions&)
[[nodiscard]] graphics::RPlot plot_equivalence(const std::vector<EquivalenceInterval>& intervals, double lower_margin,
                                               double upper_margin, bool ratio_scale = false,
                                               const std::string& x_label = "");

/// @brief Equivalence plot of a single TOST result with the margins from its options.
/// @param result Output of tost_mean() or tost_mean_difference().
/// @param options The options used.
/// @param ratio_scale Exponentiate for display.
/// @return The plot.
/// @throws std::invalid_argument As plot_equivalence().
/// @par Example
/// @code
/// const auto r = dm::stats::tost_mean({0.1, -0.2, 0.05, 0.15, -0.1, 0.0}, {.lower_margin = -0.5, .upper_margin = 0.5});
/// std::println("{}", dm::stats::plot_equivalence(r, {.lower_margin = -0.5, .upper_margin = 0.5}).subtitle_text()); // 1 equivalent, 0 inconclusive, 0 not equivalent
/// @endcode
/// @see plot_equivalence()
[[nodiscard]] graphics::RPlot plot_equivalence(const TostResult& result, const TostOptions& options,
                                               bool ratio_scale = false);

} // namespace datamunge::stats
