/** @file mediation_plots.c
 *  @brief Native mediation paths, labels and effect decomposition. */
#include <datamunge/causal/mediation_plots.h>

#include <fenv.h>
#include <math.h>

/** @brief Formats a label with the nearest rounding used by the former C++ formatter.
 *  @param text Destination string buffer.
 *  @param format Printf-style format.
 *  @param ... Values to format. */
static void append_label(datamunge_text_buffer* text, const char* format, ...) {
#ifdef FE_TONEAREST
  const int rounding = fegetround();
  const bool changed = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
#endif
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(text, format, args);
  va_end(args);
#ifdef FE_TONEAREST
  if (changed) fesetround(rounding);
#endif
}

/** @brief Reports an error from building the current label.
 *  @param text The buffer containing the label.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status label_status(const datamunge_text_buffer* text) {
  return text->failed ? datamunge_error(DATAMUNGE_NO_MEMORY, "mediation_diagram: cannot format label") : DATAMUNGE_OK;
}

/** @brief Appends one effect's estimate and, when available, its finite confidence bounds.
 *  @param text Destination string buffer.
 *  @param name Effect label.
 *  @param effect Effect estimate and confidence limits.
 *  @param digits Decimal places. */
static void append_effect(datamunge_text_buffer* text, const char* name,
                          datamunge_causal_MediationEffect effect, int digits) {
  append_label(text, "%s: %.*f", name, digits, effect.estimate);
  if (isfinite(effect.lower) && isfinite(effect.upper))
    append_label(text, "  [%.*f, %.*f]", digits, effect.lower, digits, effect.upper);
}

/** @brief Adds the three named nodes using the original positions and colors.
 *  @param diagram Target diagram.
 *  @param names Text labels in treatment, mediator, outcome order.
 *  @return Status of the first failed node, or DATAMUNGE_OK. */
static datamunge_status add_nodes(datamunge_plot_Diagram* diagram, const datamunge_text* names) {
  datamunge_plot_DiagramNodeStyle style = datamunge_plot_DiagramNodeStyle_default();
  style.fill = (datamunge_plot_RGB){219, 234, 254, 1};
  DATAMUNGE_TRY(datamunge_plot_Diagram_node(diagram, datamunge_text_of("a"),
      (datamunge_plot_DiagramPoint){0, 0}, names[0], &style));
  style.fill = (datamunge_plot_RGB){254, 243, 199, 1};
  DATAMUNGE_TRY(datamunge_plot_Diagram_node(diagram, datamunge_text_of("m"),
      (datamunge_plot_DiagramPoint){6, 3.6}, names[1], &style));
  style.fill = (datamunge_plot_RGB){220, 252, 231, 1};
  return datamunge_plot_Diagram_node(diagram, datamunge_text_of("y"),
      (datamunge_plot_DiagramPoint){12, 0}, names[2], &style);
}

/** @brief Adds three arrows and the effect summary, copying their formatted labels.
 *  @param diagram Diagram already containing the three effect nodes.
 *  @param data Valid coefficient views and effect summaries.
 *  @param interaction Whether to show the treated mediator coefficient.
 *  @param digits Decimal places.
 *  @param label Reusable text buffer, freed by the caller.
 *  @return The first error, or DATAMUNGE_OK. */
static datamunge_status add_paths(datamunge_plot_Diagram* diagram, const datamunge_causal_MediationDiagramData* data,
                                  bool interaction, int digits, datamunge_text_buffer* label) {
  const datamunge_text a = datamunge_text_of("a"), m = datamunge_text_of("m"), y = datamunge_text_of("y");
  const datamunge_plot_DiagramStroke indirect = {{217, 119, 6, 1}, 2.5, false, false};
  const datamunge_plot_DiagramStroke direct = {{37, 99, 235, 1}, 2.5, false, false};
  const double treatment = datamunge_cvec_f64_get(data->mediator_coefficients, 1);
  const double mediator = datamunge_cvec_f64_get(data->outcome_coefficients, 2);
  append_label(label, "%.*f", digits, treatment);
  DATAMUNGE_TRY(label_status(label));
  DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, a, m, datamunge_text_n(label->data, label->size), &indirect));

  DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, m, y, datamunge_text_of(NULL), &indirect));
  label->size = 0;
  if (interaction) {
    const double treated = mediator + datamunge_cvec_f64_get(data->outcome_coefficients, 3);
    append_label(label, "%.*f untreated, %.*f treated", digits, mediator, digits, treated);
  } else {
    append_label(label, "%.*f", digits, mediator);
  }
  DATAMUNGE_TRY(label_status(label));
  DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram,
      (datamunge_plot_DiagramPoint){10.4, 2.6}, datamunge_text_n(label->data, label->size), 15,
      (datamunge_plot_RGB){120, 53, 15, 1}));

  label->size = 0;
  append_effect(label, "direct ζ(0)", data->direct_control, digits);
  DATAMUNGE_TRY(label_status(label));
  DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, a, y, datamunge_text_n(label->data, label->size), &direct));

  label->size = 0;
  append_effect(label, "Natural indirect effect δ(1)", data->indirect_treated, digits);
  datamunge_text_append(label, datamunge_text_of("\n"));
  append_effect(label, "Natural direct effect ζ(0)", data->direct_control, digits);
  datamunge_text_append(label, datamunge_text_of("\n"));
  append_effect(label, "Total effect", data->total, digits);
  datamunge_text_append(label, datamunge_text_of("\n"));
  append_effect(label, "Proportion mediated", data->proportion_mediated, digits);
  DATAMUNGE_TRY(label_status(label));
  return datamunge_plot_Diagram_text(diagram,
      (datamunge_plot_DiagramPoint){6, -2.6}, datamunge_text_n(label->data, label->size), 16,
      (datamunge_plot_RGB){15, 23, 42, 1});
}

datamunge_status datamunge_causal_mediation_diagram(
    const datamunge_causal_MediationDiagramData* data, bool interaction, const datamunge_text* names,
    size_t n_names, int digits, datamunge_plot_Diagram** out) {
  if (!names || n_names != 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mediation_diagram: need treatment, mediator and outcome names");
  if (digits < 0 || digits > 6)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mediation_diagram: digits must be in [0, 6]");
  if (!data || data->mediator_coefficients.size < 2 || data->outcome_coefficients.size < (interaction ? 4u : 3u) ||
      !data->mediator_coefficients.data || !data->outcome_coefficients.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mediation_diagram: result has too few coefficients");
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mediation_diagram: missing output");

  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &diagram));
  datamunge_text_buffer label = {0};
  datamunge_status st = add_nodes(diagram, names);
  if (st == DATAMUNGE_OK) st = add_paths(diagram, data, interaction, digits, &label);
  datamunge_text_buffer_free(&label);
  if (st != DATAMUNGE_OK) {
    datamunge_plot_Diagram_free(diagram);
    return st;
  }
  *out = diagram;
  return DATAMUNGE_OK;
}
