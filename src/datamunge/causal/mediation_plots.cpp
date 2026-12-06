/// @file mediation_plots.cpp
/// @brief C++ binding for the native mediation path diagram.

#include <datamunge/causal/mediation_plots.hpp>

#include <datamunge/causal/mediation_plots.h>

#include "../plot/detail/diagram.hpp"

namespace datamunge::causal {

/// @brief Adapters private to the mediation diagram wrapper.
namespace {

/// @brief Copies a C++ effect into its C equivalent.
/// @param effect The effect estimate, standard error and confidence limits.
/// @return The native record.
datamunge_causal_MediationEffect c_effect(const MediationEffect& effect) {
  return {effect.estimate, effect.standard_error, effect.lower, effect.upper};
}

} // namespace

graphics::Diagram mediation_diagram(const MediationResult& result, bool interaction, const std::vector<std::string>& names,
                                    int digits) {
  const datamunge_causal_MediationDiagramData data{
      datamunge_cvec_f64_of(result.mediator_coefficients.data(), result.mediator_coefficients.size()),
      datamunge_cvec_f64_of(result.outcome_coefficients.data(), result.outcome_coefficients.size()),
      c_effect(result.indirect_treated), c_effect(result.direct_control), c_effect(result.total),
      c_effect(result.proportion_mediated)};
  datamunge_text labels[3]{};
  for (std::size_t i = 0; i < names.size() && i < 3; ++i) labels[i] = base::text(names[i]);
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_causal_mediation_diagram(&data, interaction, labels, names.size(), digits, &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

} // namespace datamunge::causal
