/** @file mediation_plots.h
 *  @brief Mediation path diagram with fitted paths and the effect decomposition.
 *
 *  C++: datamunge/causal/mediation_plots.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_MEDIATION_PLOTS_H
#define DATAMUNGE_CAUSAL_MEDIATION_PLOTS_H

#include <datamunge/causal/mediation.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed coefficients and effect summaries for a mediation diagram.
 *
 *  The coefficient views borrow their storage for the duration of the diagram call. The
 *  effect estimates use the response scale, even when the coefficients are log-odds.
 *  @see datamunge_causal_mediation_diagram()
 */
typedef struct datamunge_causal_MediationDiagramData {
  datamunge_cvec_f64 mediator_coefficients; /**< Intercept, treatment, then covariates. */
  datamunge_cvec_f64 outcome_coefficients;  /**< Intercept, treatment, mediator, optional interaction, then covariates. */
  datamunge_causal_MediationEffect indirect_treated;    /**< Natural indirect effect among the treated, δ(1). */
  datamunge_causal_MediationEffect direct_control;      /**< Natural direct effect under control, ζ(0). */
  datamunge_causal_MediationEffect total;               /**< Total effect. */
  datamunge_causal_MediationEffect proportion_mediated; /**< Indirect effect divided by total effect. */
} datamunge_causal_MediationDiagramData;

/** @brief Builds a treatment–mediator–outcome diagram with fitted paths and effects.
 *
 *  The mediator-to-outcome path shows coefficients for both treatment levels when there
 *  is an interaction. An effect's interval is displayed when both bounds are finite.
 *  All diagram text is copied. A failed call leaves @p out unchanged.
 *  @param data Coefficients and effects from the mediation analysis.
 *  @param interaction Whether the outcome model has a treatment-by-mediator coefficient.
 *  @param names Text labels in treatment, mediator, outcome order.
 *  @param n_names Number of labels, which must be three.
 *  @param digits Decimal places to display, from 0 to 6 inclusive.
 *  @param out Receives the new diagram. Release it with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing inputs, invalid digits,
 *          or too few coefficients, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double mediator[] = {0.5, 0.8}, outcome[] = {0.2, 0.4, 0.6};
 *  datamunge_causal_MediationDiagramData data = {0};
 *  data.mediator_coefficients = datamunge_cvec_f64_of(mediator, 2);
 *  data.outcome_coefficients = datamunge_cvec_f64_of(outcome, 3);
 *  const datamunge_text names[] = {
 *      datamunge_text_of("Treatment"), datamunge_text_of("Mediator"), datamunge_text_of("Outcome")};
 *  datamunge_plot_Diagram* diagram = NULL;
 *  if (datamunge_causal_mediation_diagram(&data, false, names, 3, 2, &diagram) == DATAMUNGE_OK)
 *    datamunge_plot_Diagram_free(diagram);
 *  @endcode
 *  @par References
 *  - K. Imai, L. Keele and D. Tingley (2010). A general approach to causal mediation analysis.
 *    Psychological Methods 15(4), 309–334. doi:10.1037/a0020761
 *  @see datamunge_causal_mediation_analysis()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_mediation_diagram(
    const datamunge_causal_MediationDiagramData* data, bool interaction, const datamunge_text* names,
    size_t n_names, int digits, datamunge_plot_Diagram** out);

DATAMUNGE_C_END
#endif
