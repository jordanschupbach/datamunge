#pragma once
/// @file mediation_plots.hpp
/// @brief Mediation path diagram with the fitted paths and the effect decomposition.

#include <datamunge/causal/mediation.hpp>
#include <datamunge/plot/diagram.hpp>

#include <string>
#include <vector>

namespace datamunge::causal {

/// @brief Mediation path diagram: treatment, mediator and outcome nodes with the fitted path
/// coefficients on the edges, and the effect decomposition with intervals beneath.
///
/// The treatment → mediator edge shows the treatment coefficient of the mediator model. The
/// mediator → outcome edge shows the mediator coefficient of the outcome model, and with an
/// interaction its value among the treated (mediator plus interaction coefficient). The
/// treatment → outcome edge shows the natural direct effect ζ(0). Beneath, the natural indirect
/// effect δ(1), the natural direct effect ζ(0), the total effect and the proportion mediated are
/// listed with their bootstrap intervals when mediation_analysis() ran a bootstrap. With logistic
/// models the coefficients are on the log-odds scale while the effects are on the response scale.
/// @param result Output of mediation_analysis().
/// @param interaction Whether the outcome model included the treatment-by-mediator term (as in
///        MediationOptions::interaction).
/// @param names Labels of the treatment, mediator and outcome.
/// @param digits Decimal places for coefficients and effects (0 to 6).
/// @return The diagram.
/// @throws std::invalid_argument If names does not have three entries, digits is out of range,
///         or the result has too few coefficients.
/// @par Example
/// @code
/// dm::causal::MediationResult r;
/// r.mediator_coefficients = {0.5, 0.8};
/// r.outcome_coefficients = {0.2, 0.4, 0.6};
/// const auto d = dm::causal::mediation_diagram(r, false);
/// std::println("{}", d.to_svg().empty()); // false
/// @endcode
/// @par References
/// - K. Imai, L. Keele and D. Tingley (2010). "A general approach to causal mediation analysis".
///   *Psychological Methods* 15(4), 309-334. doi:10.1037/a0020761
/// - R. M. Baron and D. A. Kenny (1986). "The moderator-mediator variable distinction in social
///   psychological research". *Journal of Personality and Social Psychology* 51(6), 1173-1182.
///   doi:10.1037/0022-3514.51.6.1173
/// @see mediation_analysis()
[[nodiscard]] graphics::Diagram mediation_diagram(const MediationResult& result, bool interaction = true,
                                                  const std::vector<std::string>& names = {"Treatment", "Mediator",
                                                                                           "Outcome"},
                                                  int digits = 2);

} // namespace datamunge::causal
