/// @file mediation_plots.cpp
/// @brief Mediation path diagram.

#include <datamunge/causal/mediation_plots.hpp>

#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::causal {

/// @brief Helpers private to this file.
namespace {

/// @brief One subtitle line: an effect's estimate and, when finite, its interval, to d decimals.
std::string effect_line(const std::string& name, const MediationEffect& e, int d) {
  std::string s = std::format("{}: {:.{}f}", name, e.estimate, d);
  if (std::isfinite(e.lower) && std::isfinite(e.upper)) s += std::format("  [{:.{}f}, {:.{}f}]", e.lower, d, e.upper, d);
  return s;
}

} // namespace

graphics::Diagram mediation_diagram(const MediationResult& result, bool interaction, const std::vector<std::string>& names,
                                    int digits) {
  if (names.size() != 3) throw std::invalid_argument("mediation_diagram: need treatment, mediator and outcome names");
  if (digits < 0 || digits > 6) throw std::invalid_argument("mediation_diagram: digits must be in [0, 6]");
  if (result.mediator_coefficients.size() < 2 || result.outcome_coefficients.size() < (interaction ? 4u : 3u))
    throw std::invalid_argument("mediation_diagram: result has too few coefficients");
  const int d = digits;
  const double a = result.mediator_coefficients[1], b = result.outcome_coefficients[2];
  graphics::Diagram g;
  graphics::DiagramNodeStyle treat, med, out;
  treat.fill = {219, 234, 254};
  med.fill = {254, 243, 199};
  out.fill = {220, 252, 231};
  g.node("a", {0, 0}, names[0], treat).node("m", {6, 3.6}, names[1], med).node("y", {12, 0}, names[2], out);
  graphics::DiagramStroke indirect;
  indirect.color = {217, 119, 6};
  indirect.width = 2.5;
  graphics::DiagramStroke direct;
  direct.color = {37, 99, 235};
  direct.width = 2.5;
  g.edge("a", "m", std::format("{:.{}f}", a, d), indirect);
  const std::string mb = interaction ? std::format("{:.{}f} untreated, {:.{}f} treated", b, d, b + result.outcome_coefficients[3], d)
                                     : std::format("{:.{}f}", b, d);
  // Label the mediator -> outcome edge on its outer side, away from the direct edge.
  g.edge("m", "y", {}, indirect);
  g.label({10.4, 2.6}, mb, 15, {120, 53, 15});
  g.edge("a", "y", effect_line("direct ζ(0)", result.direct_control, d), direct);
  const std::string summary = effect_line("Natural indirect effect δ(1)", result.indirect_treated, d) + "\n" +
                              effect_line("Natural direct effect ζ(0)", result.direct_control, d) + "\n" +
                              effect_line("Total effect", result.total, d) + "\n" +
                              effect_line("Proportion mediated", result.proportion_mediated, d);
  g.text({6, -2.6}, summary, 16);
  return g;
}

} // namespace datamunge::causal
