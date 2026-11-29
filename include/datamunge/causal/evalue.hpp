#pragma once
/// @file evalue.hpp
/// @brief E-values: the confounding strength needed to explain away an observed risk ratio.

#include <limits>

namespace datamunge::causal {

/// @brief E-values for a risk ratio and the confidence limit closer to the null.
struct EValue {
    double point{};  ///< E-value of the estimate.
    double limit{};  ///< E-value of the confidence limit closer to 1 (1 if the interval contains 1; NaN without limits).
};

/// @brief Bias factor of an unmeasured confounder, \f$B=RR_{EU}RR_{UD}/(RR_{EU}+RR_{UD}-1)\f$.
///
/// The largest factor by which a confounder with risk ratios RR_EU (exposure–confounder) and
/// RR_UD (confounder–outcome), both at least 1, can shift an observed risk ratio (Ding and
/// VanderWeele 2016).
/// @param exposure_confounder RR_EU (at least 1).
/// @param confounder_outcome RR_UD (at least 1).
/// @return The bias factor B.
/// @throws std::invalid_argument If either ratio is below 1 or not finite.
/// @par Example
/// @code
/// std::println("{:.2f}", dm::causal::bias_factor(2.25, 2.5)); // 1.50
/// @endcode
/// @par References
/// - P. Ding and T. J. VanderWeele (2016). "Sensitivity analysis without assumptions".
///   *Epidemiology* 27(3), 368-377. doi:10.1097/EDE.0000000000000457
/// @see e_value()
double bias_factor(double exposure_confounder, double confounder_outcome);

/// @brief E-value of an observed risk ratio and of its confidence interval.
///
/// The E-value is the smallest strength of association, on the risk-ratio scale, that an
/// unmeasured confounder would need with both the exposure and the outcome to fully explain away
/// the estimate: \f$E=RR+\sqrt{RR(RR-1)}\f$ for RR ≥ 1, applied to 1/RR when RR < 1. The limit
/// E-value uses the confidence limit closer to 1 and is 1 when the interval contains 1.
/// @param risk_ratio Observed risk ratio (positive).
/// @param lower Lower confidence limit (NaN: none).
/// @param upper Upper confidence limit (NaN: none).
/// @return The point and limit E-values.
/// @throws std::invalid_argument For a nonpositive or nonfinite ratio, or limits that do not
///         bracket it.
/// @par Example
/// @code
/// const auto e = dm::causal::e_value(3.9, 1.8, 8.7);
/// std::println("{:.2f} {:.2f}", e.point, e.limit); // 7.26 3.00
/// @endcode
/// @par References
/// - T. J. VanderWeele and P. Ding (2017). "Sensitivity analysis in observational research:
///   introducing the E-value". *Annals of Internal Medicine* 167(4), 268-274.
///   doi:10.7326/M16-2607
/// @see bias_factor(), rosenbaum_sensitivity_value()
EValue e_value(double risk_ratio, double lower = std::numeric_limits<double>::quiet_NaN(),
               double upper = std::numeric_limits<double>::quiet_NaN());

} // namespace datamunge::causal
