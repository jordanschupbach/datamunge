#pragma once
/// @file survey_plots.hpp
/// @brief Survey figures: domain estimates with design-based and naive intervals, and the
/// weight changes made by calibration.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/survey.hpp>
#include <datamunge/stats/survey_calibration.hpp>

#include <limits>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Domain estimates: the weighted mean of `y` in each domain with its design-based
/// (linearization) confidence interval, beside the interval that treats the sample as
/// independent draws with the same weights.
///
/// Design-based intervals are blue and naive ones grey, drawn just below them. The subtitle gives
/// the median design effect \f$(\mathrm{SE}_{design}/\mathrm{SE}_{naive})^2\f$ over domains. Known
/// population values (for simulations) are drawn as red ticks. Domains may overlap.
/// @param design The sampling design (strata, clusters, weights, finite-population correction).
/// @param y Outcome per unit.
/// @param domains Membership of each unit in each domain (one vector per domain).
/// @param names Domain names.
/// @param truth Population domain means (empty: none).
/// @param x_label Axis label (empty: "Weighted mean").
/// @return The plot.
/// @throws std::invalid_argument For no domains, mismatched lengths, an empty domain, or as
///         survey_mean().
/// @par Example
/// @code
/// dm::stats::SurveyDesign d{.weights = std::vector<double>(6, 10.0), .clusters = {1, 1, 2, 2, 3, 3}};
/// const std::vector<double> y{1, 2, 3, 4, 5, 6};
/// const auto p = dm::stats::plot_survey_domains(d, y, {{true, true, true, true, true, true}}, {"All"});
/// std::println("{}", p.title_text()); // Domain estimates
/// @endcode
/// @par References
/// - T. Lumley (2010). *Complex Surveys: A Guide to Analysis Using R*. Wiley, chapters 2-3.
/// - L. Kish (1965). *Survey Sampling*. Wiley, section 8.2 (design effect).
/// @see survey_mean(), plot_calibration_weights()
[[nodiscard]] graphics::RPlot plot_survey_domains(const SurveyDesign& design, const std::vector<double>& y,
                                                  const std::vector<std::vector<bool>>& domains,
                                                  const std::vector<std::string>& names,
                                                  const std::vector<double>& truth = {},
                                                  const std::string& x_label = "");

/// @brief Calibration weight changes: the distribution of the adjustment factors g with any
/// bounds (left), and g against an auxiliary variable (right, when given).
///
/// The subtitle of the left panel gives the range of g and Kish's effective sample size
/// \f$(\sum w)^2/\sum w^2\f$ before and after calibration; calibration that buys bias
/// reduction with very unequal weights shows up as a falling effective sample size.
/// @param base_weights Design weights before calibration.
/// @param result Output of calibrate_weights() or rake_weights() for the same units.
/// @param lower Lower bound on g used (−∞: none drawn).
/// @param upper Upper bound on g used (+∞: none drawn).
/// @param covariate Auxiliary variable for the right panel (empty: omit it).
/// @param covariate_name Its axis label.
/// @return A 1 × 2 layout (1 × 1 without covariate).
/// @throws std::invalid_argument For mismatched sizes or no units.
/// @par Example
/// @code
/// dm::stats::CalibrationResult r;
/// r.g = {0.8, 1.0, 1.2, 1.4};
/// r.weights = {8, 10, 12, 14};
/// const auto l = dm::stats::plot_calibration_weights({10, 10, 10, 10}, r);
/// std::println("{}", l.panel(0).subtitle_text()); // g from 0.8 to 1.4; effective n 4.0 → 3.8
/// @endcode
/// @par References
/// - J.-C. Deville and C.-E. Särndal (1992). "Calibration estimators in survey sampling".
///   *Journal of the American Statistical Association* 87(418), 376-382.
///   doi:10.1080/01621459.1992.10475217
/// - L. Kish (1992). "Weighting for unequal Pi". *Journal of Official Statistics* 8(2), 183-200.
/// @see calibrate_weights(), rake_weights()
[[nodiscard]] graphics::RLayout plot_calibration_weights(const std::vector<double>& base_weights,
                                                         const CalibrationResult& result,
                                                         double lower = -std::numeric_limits<double>::infinity(),
                                                         double upper = std::numeric_limits<double>::infinity(),
                                                         const std::vector<double>& covariate = {},
                                                         const std::string& covariate_name = "");

} // namespace datamunge::stats
