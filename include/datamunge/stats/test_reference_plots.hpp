#pragma once
/// @file test_reference_plots.hpp
/// @brief Null distribution of a test statistic with its rejection region and the observed value.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/null_reference.hpp>

namespace datamunge::stats {

/// @brief Test reference plot: the null density (or probability mass) of a statistic, the
/// rejection region of a level-α test shaded in red, and the observed statistic.
///
/// Works for any NullReference: z, t, chi-square and F statistics are drawn as densities over the
/// central 99.9% of the null (extended to include the statistic), and exact rank distributions as
/// probability bars, with rejected support points in red. The subtitle gives the statistic, its
/// p-value from reference_p_value() and the critical values; for discrete references it also
/// gives the attained size, which is at most α.
/// @param reference The null reference.
/// @param statistic Observed statistic.
/// @param alternative Tail.
/// @param alpha Level in (0, 1).
/// @param statistic_name Axis label of the statistic.
/// @return The plot.
/// @throws std::invalid_argument For a nonfinite statistic or α outside (0, 1).
/// @par Example
/// @code
/// const auto p = dm::stats::test_reference_plot(dm::stats::NullReference::chi_squared(2), 7.2);
/// std::println("{}", p.subtitle_text()); // observed 7.2, p = 0.0273; reject at 5% if ≥ 5.99
/// @endcode
/// @par References
/// - E. L. Lehmann and J. P. Romano (2005). *Testing Statistical Hypotheses*, 3rd ed. Springer,
///   chapter 3. doi:10.1007/0-387-27605-X
/// @see NullReference, reference_p_value(), reference_critical_values(), t_test_reference_plot()
[[nodiscard]] graphics::RPlot test_reference_plot(const NullReference& reference, double statistic,
                                                  Alternative alternative = Alternative::TwoSided,
                                                  double alpha = 0.05, const std::string& statistic_name = "Statistic");

} // namespace datamunge::stats
