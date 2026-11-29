#pragma once
/// @file heterogeneity_plots.hpp
/// @brief Heterogeneous-effect figure: sorted conditional effects with intervals and a subgroup
/// forest plot.

#include <datamunge/causal/heterogeneity.hpp>
#include <datamunge/plot/plot.hpp>

#include <vector>

namespace datamunge::causal {

/// @brief Heterogeneous-effect plot: unit-level conditional average treatment effects sorted
/// from smallest to largest with pointwise intervals (left), and subgroup effects as a forest plot
/// (right), both against the overall ATE.
///
/// The left panel puts units on the x axis by rank of their fitted CATE, so the curve's rise
/// shows how much the effect varies and the band how precisely; the subtitle counts units whose
/// interval lies wholly above or below zero. The right panel draws each subgroup's estimate and
/// interval with its size. Dashed reference: the ATE; solid: zero. Optional true effects (for
/// simulations) are drawn in red in the left panel at each unit's rank.
/// @param cate Output of best_linear_projection() or any fit with per-unit effects and limits.
/// @param subgroups Output of subgroup_effects() (empty: omit the right panel).
/// @param ate Overall average treatment effect.
/// @param truth True CATE of each unit (empty: none).
/// @return A 1 × 2 layout (1 × 1 without subgroups).
/// @throws std::invalid_argument If cate has no units or mismatched lengths, or truth has the
///         wrong length.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(4, 1, {0, 1, 2, 3});
/// const auto b = dm::causal::best_linear_projection({1, 3.5, 4.5, 7}, x);
/// const auto s = dm::causal::subgroup_effects({1, 3.5, 4.5, 7}, {"low", "low", "high", "high"});
/// std::println("{}", dm::causal::plot_heterogeneous_effects(b, s, 4).panel_count()); // 2
/// @endcode
/// @par References
/// - S. Athey and G. W. Imbens (2016). "Recursive partitioning for heterogeneous causal effects".
///   *Proceedings of the National Academy of Sciences* 113(27), 7353-7360.
///   doi:10.1073/pnas.1510489113
/// - V. Semenova and V. Chernozhukov (2021). "Debiased machine learning of conditional average
///   treatment effects and other causal functions". *The Econometrics Journal* 24(2), 264-289.
///   doi:10.1093/ectj/utaa027
/// @see best_linear_projection(), subgroup_effects()
[[nodiscard]] graphics::RLayout plot_heterogeneous_effects(const LinearCate& cate,
                                                           const std::vector<SubgroupEffect>& subgroups, double ate,
                                                           const std::vector<double>& truth = {});

} // namespace datamunge::causal
