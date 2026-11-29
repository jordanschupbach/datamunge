#pragma once
/// @file control_chart_rules.hpp
/// @brief Supplementary run rules (Western Electric, Nelson) for Shewhart charts, the
/// decomposition of a Hotelling T² signal into variable contributions, and their plots.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/control_chart.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Run-rule patterns, numbered as Nelson (1984) except `eight_same_side`, which is
/// the fourth Western Electric rule.
enum class RunRule {
    beyond_limits = 1,        ///< One point beyond a control limit (zone A edge, 3σ).
    nine_same_side = 2,       ///< Nine points in a row on the same side of the centre line.
    six_trend = 3,            ///< Six points in a row steadily increasing or decreasing.
    fourteen_alternating = 4, ///< Fourteen points in a row alternating up and down.
    two_of_three_a = 5,       ///< Two of three points in a row beyond 2σ on the same side.
    four_of_five_b = 6,       ///< Four of five points in a row beyond 1σ on the same side.
    fifteen_c = 7,            ///< Fifteen points in a row within 1σ of the centre line (either side).
    eight_outside_c = 8,      ///< Eight points in a row beyond 1σ on either side (none within 1σ).
    eight_same_side = 9,      ///< Eight points in a row on the same side (Western Electric rule 4).
};

/// @brief Rule sets for run_rule_violations().
enum class RuleSet {
    western_electric, ///< Rules 1, 5, 6 and eight on one side (Western Electric 1956).
    nelson,           ///< Nelson's eight rules.
};

/// @brief One run-rule signal: the point that completes the pattern.
struct RuleViolation {
    std::size_t position{}; ///< Position in ControlChart::points (zero-based).
    RunRule rule{};         ///< Pattern detected.
};

/// @brief Applies supplementary run rules to a Shewhart chart.
///
/// Zones are measured in units of \f$\sigma=(\mathrm{UCL}-\mathrm{CL})/k\f$ above the centre line
/// and \f$(\mathrm{CL}-\mathrm{LCL})/k\f$ below it, point by point, so variable limits are handled;
/// a lower limit clipped at zero compresses the lower zones. Each violation is reported at the
/// point that completes the pattern, once per pattern and point; a point may break several
/// rules. Ties (equal successive values) break trends and alternation. Points are evaluated over
/// the whole chart, baseline included.
/// @param chart A Shewhart chart (individuals, X-bar, attribute charts).
/// @param rules Rule set.
/// @param sigma_multiplier The k used to place the chart's limits.
/// @return The violations, ordered by position and then rule number.
/// @throws std::invalid_argument For a nonpositive multiplier or a point whose limits do not
///         bracket its centre line.
/// @par Example
/// @code
/// std::vector<double> x(12, 10.0);
/// for (int i = 0; i < 12; ++i) x[i] += i % 2 ? 0.1 : -0.1;
/// for (int i = 0; i < 9; ++i) x.push_back(10.05);
/// const auto chart = dm::stats::individuals_chart(x, {.baseline_size = 12});
/// std::println("{}", dm::stats::run_rule_violations(chart, dm::stats::RuleSet::nelson).size()); // 9
/// @endcode
/// @par References
/// - Western Electric Company (1956). *Statistical Quality Control Handbook*. Western Electric,
///   Indianapolis.
/// - L. S. Nelson (1984). "The Shewhart control chart — tests for special causes". *Journal of
///   Quality Technology* 16(4), 237-239. doi:10.1080/00224065.1984.11978921
/// @see plot_run_rules()
std::vector<RuleViolation> run_rule_violations(const ControlChart& chart, RuleSet rules = RuleSet::western_electric,
                                               double sigma_multiplier = 3.0);

/// @brief Control chart with run-rule signals: the statistic with centre line, control limits and
/// the 1σ and 2σ zone boundaries, points that complete a pattern circled in red and labelled with
/// their rule numbers.
///
/// Points beyond the limits are rule 1. The subtitle counts the signalling points and lists the
/// rules found.
/// @param chart A Shewhart chart.
/// @param rules Rule set.
/// @param sigma_multiplier The k used to place the chart's limits.
/// @return The plot.
/// @throws std::invalid_argument As run_rule_violations(), or for an empty chart.
/// @par Example
/// @code
/// const auto chart = dm::stats::individuals_chart({1, 2, 1, 2, 1, 2, 1, 2, 9});
/// std::println("{}", dm::stats::plot_run_rules(chart).title_text()); // Individuals chart with run rules
/// @endcode
/// @par References
/// - L. S. Nelson (1984), as run_rule_violations().
/// - D. C. Montgomery (2019). *Introduction to Statistical Quality Control*, 8th ed. Wiley,
///   section 5.3.6.
/// @see run_rule_violations()
[[nodiscard]] graphics::RPlot plot_run_rules(const ControlChart& chart, RuleSet rules = RuleSet::western_electric,
                                             double sigma_multiplier = 3.0);

/// @brief Decomposition of one observation's Hotelling T² with known target and covariance.
struct T2Decomposition {
    double total{};                   ///< \f$T^2=(x-\mu)^\top\Sigma^{-1}(x-\mu)\f$.
    std::vector<double> unconditional; ///< \f$T_j^2=(x_j-\mu_j)^2/\sigma_{jj}\f$: variable j on its own.
    /// \f$T^2_{j\cdot\text{rest}}=T^2-T^2_{(-j)}\f$: what variable j adds given all the others,
    /// i.e. its squared standardized residual from the regression on the others.
    std::vector<double> conditional;
    double critical{};                ///< \f$\chi^2_1\f$ quantile at 1 − alpha for the terms.
    double total_critical{};          ///< \f$\chi^2_p\f$ quantile at 1 − alpha for the total.
};

/// @brief Mason–Tracy–Young style decomposition of a T² signal, for known parameters.
///
/// The unconditional term flags a variable that is unusual by itself; the conditional term flags
/// a variable that is unusual given the values of the others (a broken relationship). With
/// known parameters each term is \f$\chi^2_1\f$ under control.
/// @param observation The observation.
/// @param target Mean vector μ.
/// @param covariance Covariance Σ (positive definite).
/// @param alpha Level of the critical values.
/// @return The decomposition.
/// @throws std::invalid_argument For mismatched sizes, a covariance that is not positive
///         definite, or alpha outside (0, 1).
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> s(2, 2, {1, 0.85, 0.85, 1});
/// const auto d = dm::stats::t2_decomposition({1.5, -1.5}, {0, 0}, s);
/// std::println("{:.1f} {:.2f} {:.2f}", d.total, d.unconditional[0], d.conditional[0]); // 30.0 2.25 27.75
/// @endcode
/// @par References
/// - R. L. Mason, N. D. Tracy and J. C. Young (1995). "Decomposition of T² for multivariate
///   control chart interpretation". *Journal of Quality Technology* 27(2), 99-108.
///   doi:10.1080/00224065.1995.11979573
/// @see hotelling_t2_chart(), plot_t2_decomposition()
T2Decomposition t2_decomposition(const std::vector<double>& observation, const std::vector<double>& target,
                                 const linalg::DenseMatrix<double>& covariance, double alpha = 0.0027);

/// @brief T² decomposition plot: the unconditional (light) and conditional (dark) terms of each
/// variable as paired bars against the \f$\chi^2_1\f$ critical value (red line); terms above it
/// are red. The subtitle gives T², its \f$\chi^2_p\f$ limit and the term limit.
/// @param decomposition Output of t2_decomposition().
/// @param names Variable names (empty: "X1", …).
/// @param title Plot title (empty: "T² decomposition").
/// @return The plot.
/// @throws std::invalid_argument For an empty decomposition or a name count that does not match.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> s(2, 2, {1, 0.85, 0.85, 1});
/// const auto p = dm::stats::plot_t2_decomposition(dm::stats::t2_decomposition({1.5, -1.5}, {0, 0}, s));
/// std::println("{}", p.subtitle_text()); // T² 30.0 (limit 11.8); light: alone, dark: given others; line 9.0
/// @endcode
/// @see t2_decomposition()
[[nodiscard]] graphics::RPlot plot_t2_decomposition(const T2Decomposition& decomposition,
                                                    const std::vector<std::string>& names = {},
                                                    const std::string& title = "");

} // namespace datamunge::stats
