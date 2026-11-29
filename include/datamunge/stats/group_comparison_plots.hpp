#pragma once
/// @file group_comparison_plots.hpp
/// @brief Pairwise two-sample tests between groups with adjusted p-values, and the group
/// comparison plot (box or raincloud) with significance brackets.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/p_adjust.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Two-sample test used for pairwise group comparisons.
enum class PairwiseTest {
    welch,    ///< Welch t-test (unequal variances); estimate is the difference in means.
    rank_sum, ///< Wilcoxon rank-sum test; estimate is the difference in medians.
};

/// @brief One pairwise comparison between groups `first` and `second` (first < second).
/// @par Example
/// @code
/// const auto r = dm::stats::pairwise_group_tests({{1, 2, 3}, {4, 5, 6}});
/// std::println("{} {}", r[0].first, r[0].second); // 0 1
/// @endcode
/// @see pairwise_group_tests()
struct GroupPairTest {
    std::size_t first{};    ///< Index of the first group.
    std::size_t second{};   ///< Index of the second group.
    double estimate{};      ///< Second minus first: difference in means (Welch) or medians (rank sum).
    double statistic{};     ///< t or W.
    double p_value{};       ///< Unadjusted two-sided p-value.
    double p_adjusted{};    ///< p-value adjusted over all pairs.
};

/// @brief All k(k − 1)/2 pairwise two-sided tests between groups, with p-values adjusted together.
/// @param groups At least two groups, each valid for the chosen test (Welch: at least two values
///        and not all equal).
/// @param test Two-sample test.
/// @param adjust Multiple-testing adjustment (default Holm, which controls the familywise error
///        rate).
/// @return Comparisons in the order (0, 1), (0, 2), …, (1, 2), ….
/// @throws std::invalid_argument For fewer than two groups, or as the underlying test.
/// @par Example
/// @code
/// const auto r = dm::stats::pairwise_group_tests({{1, 2, 3, 4}, {3, 4, 5, 6}, {8, 9, 10, 11}});
/// std::println("{} {:.1f}", r.size(), r[1].estimate); // 3 7.0
/// @endcode
/// @par References
/// - S. Holm (1979). "A simple sequentially rejective multiple test procedure". *Scandinavian
///   Journal of Statistics* 6(2), 65-70. https://www.jstor.org/stable/4615733
/// @see plot_group_comparison(), p_adjust()
[[nodiscard]] std::vector<GroupPairTest> pairwise_group_tests(const std::vector<std::vector<double>>& groups,
                                                              PairwiseTest test = PairwiseTest::welch,
                                                              PAdjustMethod adjust = PAdjustMethod::Holm);

/// @brief Display style for plot_group_comparison().
enum class GroupPlotStyle {
    box,       ///< Box plots with jittered points.
    raincloud, ///< Half density (cloud) on the right, a narrow box, and jittered points on the left.
};

/// @brief Group comparison plot: each group as a box plot or raincloud, with brackets above for
/// the pairwise tests labelled by their adjusted p-values.
///
/// Brackets are stacked so that shorter spans sit lower. Labels read "p = …" with the adjusted
/// p-value, and brackets with adjusted p at or above `alpha` are drawn in grey (or omitted when
/// `significant_only`). The subtitle names the test and the adjustment. Points are jittered
/// deterministically from `seed`.
/// @param groups At least two groups.
/// @param names Group names (empty: "1", "2", …).
/// @param test Two-sample test.
/// @param adjust Multiple-testing adjustment.
/// @param style Box or raincloud.
/// @param alpha Level that separates highlighted brackets.
/// @param significant_only Draw only brackets with adjusted p below alpha.
/// @param seed Jitter seed.
/// @return The plot, with groups at x = 1, 2, ….
/// @throws std::invalid_argument As pairwise_group_tests(), or for a names size mismatch or alpha
///         outside (0, 1).
/// @par Example
/// @code
/// const auto p = dm::stats::plot_group_comparison({{1, 2, 3, 4}, {3, 4, 5, 6}, {8, 9, 10, 11}}, {"a", "b", "c"});
/// std::println("{}", p.subtitle_text()); // Welch t-tests, Holm-adjusted p-values
/// @endcode
/// @par References
/// - M. Allen, D. Poggiali, K. Whitaker, T. R. Marshall and R. A. Kievit (2019). "Raincloud
///   plots: a multi-platform tool for robust data visualization". *Wellcome Open Research* 4:63.
///   doi:10.12688/wellcomeopenres.15191.1
/// @see pairwise_group_tests()
[[nodiscard]] graphics::RPlot plot_group_comparison(const std::vector<std::vector<double>>& groups,
                                                    const std::vector<std::string>& names = {},
                                                    PairwiseTest test = PairwiseTest::welch,
                                                    PAdjustMethod adjust = PAdjustMethod::Holm,
                                                    GroupPlotStyle style = GroupPlotStyle::box, double alpha = 0.05,
                                                    bool significant_only = false, std::uint64_t seed = 1);

} // namespace datamunge::stats
