#pragma once
/// @file balance_plots.hpp
/// @brief Figures for weighting and matching designs: covariate balance (love) plots,
/// propensity-score overlap, and the distribution of weights.

#include <datamunge/causal/matching.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::causal {

/// @brief Covariate balance ("love") plot: the absolute standardized mean difference and the
/// variance ratio of each covariate for one or more samples, such as before and after matching.
///
/// The left panel draws |SMD| with a threshold line (0.1 by convention); the right panel draws
/// the treated-over-control variance ratio on a log scale with lines at 1/2 and 2. Binary
/// covariates have no variance ratio (NaN) and are omitted there. The subtitle reports each
/// sample's largest |SMD|.
/// @param samples Balance summaries, e.g. {match.before, match.after}.
/// @param sample_names One name per summary.
/// @param covariates One name per covariate.
/// @param threshold |SMD| threshold.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If no samples are given, the names do not match, or a summary
///         has the wrong number of covariates.
/// @par Example
/// @code
/// dm::causal::CovariateBalance a, b;
/// a.standardized_difference = {0.5, -0.3}, a.variance_ratio = {1.5, NAN};
/// b.standardized_difference = {0.05, 0.02}, b.variance_ratio = {1.1, NAN};
/// const auto l = dm::causal::plot_balance({a, b}, {"before", "after"}, {"age", "male"});
/// std::println("{}", l.panel(0).subtitle_text()); // largest |SMD|: before 0.500, after 0.050
/// @endcode
/// @par References
/// - P. C. Austin (2009). "Balance diagnostics for comparing the distribution of baseline
///   covariates between treatment groups in propensity-score matched samples". *Statistics in
///   Medicine* 28(25), 3083-3107. doi:10.1002/sim.3697
/// - E. A. Stuart (2010). "Matching methods for causal inference: a review and a look forward".
///   *Statistical Science* 25(1), 1-21. doi:10.1214/09-STS313
/// @see covariate_balance(), propensity_score_match(), entropy_balance()
[[nodiscard]] graphics::RLayout plot_balance(const std::vector<CovariateBalance>& samples,
                                             const std::vector<std::string>& sample_names,
                                             const std::vector<std::string>& covariates, double threshold = 0.1);

/// @brief Propensity-score overlap: mirrored histograms of the scores of treated units (above
/// the axis) and controls (below), optionally with the weighted control histogram as an outline.
///
/// Regions where one group has scores and the other has none lack common support: estimates
/// there rely on extrapolation, and weights for the few units there become large. The subtitle
/// reports the number of units in each group outside the other group's range of scores.
/// @param propensity Scores in [0, 1].
/// @param treatment 0/1 treatment indicators.
/// @param weights Optional control weights (e.g. matching or ATT weights; empty: none).
/// @param bins Histogram bins on [0, 1].
/// @return The plot.
/// @throws std::invalid_argument If the lengths differ, a score is outside [0, 1], an indicator
///         is not 0/1, a group is empty or bins is zero.
/// @par Example
/// @code
/// const auto p = dm::causal::plot_propensity_overlap({0.2, 0.3, 0.6, 0.7}, {0, 0, 1, 1}, {}, 10);
/// std::println("{}", p.subtitle_text()); // outside the other group's range: 2 treated, 2 controls
/// @endcode
/// @par References
/// - R. K. Crump, V. J. Hotz, G. W. Imbens and O. A. Mitnik (2009). "Dealing with limited overlap
///   in estimation of average treatment effects". *Biometrika* 96(1), 187-199.
///   doi:10.1093/biomet/asn055
/// @see propensity_scores()
[[nodiscard]] graphics::RPlot plot_propensity_overlap(const std::vector<double>& propensity,
                                                      const std::vector<int>& treatment,
                                                      const std::vector<double>& weights = {}, std::size_t bins = 30);

/// @brief Distribution of unit weights in each treatment group, on a log scale, with each group's
/// Kish effective sample size and optional truncation points.
///
/// Weights are drawn as dots, one per unit with a positive weight, jittered vertically within
/// each group's row. A long right tail means a few units dominate the weighted estimate; the
/// effective sample size \f$(\sum w)^2/\sum w^2\f$ quantifies the loss. Truncation points are
/// drawn as red vertical lines, with the number of weights above each in the subtitle.
/// @param weights Nonnegative weights (zero weights are left out).
/// @param treatment 0/1 treatment indicators.
/// @param truncation Weight values at which truncation is being considered (empty: none).
/// @return The plot.
/// @throws std::invalid_argument If the lengths differ, a weight is negative or not finite, an
///         indicator is not 0/1, or a group has no positive weight.
/// @par Example
/// @code
/// const auto p = dm::causal::plot_weights({1, 1, 1, 3, 1}, {1, 1, 0, 0, 0});
/// std::println("{}", p.subtitle_text()); // ESS: treated 2 of 2, controls 2.27 of 3
/// @endcode
/// @par References
/// - L. Kish (1965). *Survey Sampling*. Wiley.
/// - S. R. Cole and M. A. Hernán (2008). "Constructing inverse probability weights for marginal
///   structural models". *American Journal of Epidemiology* 168(6), 656-664.
///   doi:10.1093/aje/kwn164
/// @see entropy_balance(), weighted_effect()
[[nodiscard]] graphics::RPlot plot_weights(const std::vector<double>& weights, const std::vector<int>& treatment,
                                           const std::vector<double>& truncation = {});

} // namespace datamunge::causal
