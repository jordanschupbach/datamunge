#pragma once
/// @file sensitivity_plots.hpp
/// @brief Sensitivity-analysis figures: Rosenbaum p-value bounds against Γ and E-value contours.

#include <datamunge/causal/rosenbaum.hpp>
#include <datamunge/plot/plot.hpp>

#include <limits>
#include <string>
#include <vector>

namespace datamunge::causal {

/// @brief Rosenbaum sensitivity plot: the upper and lower bounds on the one-sided p-value against
/// the allowed hidden bias Γ, with the significance level and the sensitivity value.
///
/// The band between the bounds holds every p-value consistent with hidden bias of at most Γ. The
/// sensitivity value, where the upper bound first reaches α, is found by linear interpolation
/// between the supplied Γ values and marked with a vertical line. Works with any of the
/// rosenbaum_* tests.
/// @param bounds Bounds at increasing Γ (at least two).
/// @param alpha Significance level in (0, 1).
/// @return The plot.
/// @throws std::invalid_argument For fewer than two bounds, Γ not increasing, or α outside (0, 1).
/// @par Example
/// @code
/// std::vector<dm::causal::RosenbaumBound> b;
/// for (double g : {1.0, 1.5, 2.0}) b.push_back(dm::causal::rosenbaum_sign_test(70, 30, g));
/// std::println("{}", dm::causal::plot_rosenbaum(b).title_text()); // Sensitivity to hidden bias
/// @endcode
/// @par References
/// - P. R. Rosenbaum (2002). *Observational Studies*, 2nd ed. Springer, chapter 4.
///   doi:10.1007/978-1-4757-3692-2
/// @see rosenbaum_wilcoxon(), rosenbaum_sensitivity_value(), plot_evalue()
[[nodiscard]] graphics::RPlot plot_rosenbaum(const std::vector<RosenbaumBound>& bounds, double alpha = 0.05);

/// @brief E-value contour plot: the pairs of confounder–exposure and confounder–outcome risk
/// ratios that would just explain away the estimate and its confidence limit.
///
/// Each curve is \f$RR_{EU}RR_{UD}/(RR_{EU}+RR_{UD}-1)=RR^*\f$, with RR* the estimate (or its
/// reciprocal when below 1) or the confidence limit closer to 1. Confounders above and to the right
/// of a curve are strong enough to move the estimate (or the limit) to the null. The E-values are
/// where the curves cross the diagonal. Benchmarks, such as the associations of measured
/// covariates, can be added as labelled points.
/// @param risk_ratio Observed risk ratio.
/// @param lower Lower confidence limit (NaN: none).
/// @param upper Upper confidence limit (NaN: none).
/// @param benchmark_exposure RR_EU of each benchmark (each at least 1).
/// @param benchmark_outcome RR_UD of each benchmark (each at least 1).
/// @param benchmark_names Label of each benchmark.
/// @return The plot.
/// @throws std::invalid_argument As e_value(), for an estimate of exactly 1, or for benchmark
///         vectors of different lengths or ratios below 1.
/// @par Example
/// @code
/// const auto p = dm::causal::plot_evalue(3.9, 1.8, 8.7);
/// std::println("{}", p.subtitle_text()); // E-value 7.26 for the estimate, 3 for the limit
/// @endcode
/// @par References
/// - T. J. VanderWeele and P. Ding (2017). "Sensitivity analysis in observational research:
///   introducing the E-value". *Annals of Internal Medicine* 167(4), 268-274.
///   doi:10.7326/M16-2607
/// @see e_value(), bias_factor(), plot_rosenbaum()
[[nodiscard]] graphics::RPlot plot_evalue(double risk_ratio, double lower = std::numeric_limits<double>::quiet_NaN(),
                                          double upper = std::numeric_limits<double>::quiet_NaN(),
                                          const std::vector<double>& benchmark_exposure = {},
                                          const std::vector<double>& benchmark_outcome = {},
                                          const std::vector<std::string>& benchmark_names = {});

} // namespace datamunge::causal
