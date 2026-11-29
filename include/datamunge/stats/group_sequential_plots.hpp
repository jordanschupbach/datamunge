#pragma once
/// @file group_sequential_plots.hpp
/// @brief Group-sequential boundary plot with the observed statistic path, and the spending
/// functions.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/group_sequential.hpp>

#include <vector>

namespace datamunge::stats {

/// @brief Group-sequential design figure: efficacy and futility boundaries on the Z scale against
/// the information fraction with the observed Z path (left), and the alpha- and beta-spending
/// functions as proportions of their totals with the amounts spent at each look (right).
///
/// The region above the efficacy boundary (stop and reject) is shaded red and the region below
/// the futility boundary (stop and accept) blue. The observed path is drawn up to its last look,
/// or to its first efficacy crossing, where the trial stops;
/// the subtitle reports the decision at the first look whose statistic crosses a boundary, or
/// "continue" when none does.
/// @param design Output of group_sequential_futility().
/// @param observed_z Observed Z statistics at the first looks (at most one per look; empty: none).
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument For more observed statistics than looks, or a NaN statistic.
/// @par Example
/// @code
/// const auto d = dm::stats::group_sequential_futility({0.5, 1}, {}, {.alpha = 0.2});
/// const auto l = dm::stats::plot_group_sequential(d, {2.9});
/// std::println("{}", l.panel(0).subtitle_text()); // look 1: Z = 2.9 between boundaries, continue
/// @endcode
/// @par References
/// - K. K. G. Lan and D. L. DeMets (1983). "Discrete sequential boundaries for clinical trials".
///   *Biometrika* 70(3), 659-663. doi:10.1093/biomet/70.3.659
/// - C. Jennison and B. W. Turnbull (2000). *Group Sequential Methods with Applications to
///   Clinical Trials*. Chapman & Hall/CRC. doi:10.1201/9781584888581
/// @see group_sequential_futility(), alpha_spent()
[[nodiscard]] graphics::RLayout plot_group_sequential(const FutilityDesign& design,
                                                      const std::vector<double>& observed_z = {});

} // namespace datamunge::stats
