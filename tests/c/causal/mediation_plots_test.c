/** @file mediation_plots_test.c
 *  @brief Exercises the native diagram's labels, strided coefficients and validation. */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/mediation_plots.h>

#include "../check.h"

#include <fenv.h>
#include <math.h>
#include <string.h>

int main(void) {
  double mediator[] = {0.8, 99, 0.5};
  const double outcome[] = {0.2, 99, 0.4, 99, 0.6, 99, 0.5};
  datamunge_causal_MediationDiagramData data = {
      {mediator + 2, 2, -2}, {outcome, 4, 2},
      {0.88, 0.1, 0.7, 1.05}, {0.65, 0.1, 0.45, 0.85}, {1.53, 0.1, 1.3, 1.75}, {0.58, 0, NAN, NAN}};
  char treatment[] = "Treatment & control";
  const datamunge_text names[] = {
      datamunge_text_of(treatment), datamunge_text_of("Mediator"), datamunge_text_of("Outcome")};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_causal_mediation_diagram(&data, true, names, 3, 2, &diagram));
  if (!diagram) return check_finish();

  CHECK(datamunge_plot_Diagram_unit(diagram) == 64);
  CHECK(datamunge_plot_Diagram_max_width(diagram) == 1100);
  treatment[0] = 'X';
  mediator[0] = 99;
  char* svg = NULL;
  size_t svg_size = 0;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, &svg_size));
  CHECK(svg && svg_size == strlen(svg));
  CHECK(svg && strstr(svg, "Treatment &amp; control"));
  CHECK(svg && strstr(svg, ">0.80</text>"));
  CHECK(svg && strstr(svg, "0.60 untreated, 1.10 treated"));
  CHECK(svg && strstr(svg, "Natural indirect effect δ(1): 0.88  [0.70, 1.05]"));
  CHECK(svg && strstr(svg, "Natural direct effect ζ(0): 0.65  [0.45, 0.85]"));
  CHECK(svg && strstr(svg, "Total effect: 1.53  [1.30, 1.75]"));
  CHECK(svg && strstr(svg, "Proportion mediated: 0.58</text>"));
  datamunge_free(svg);

  datamunge_plot_Diagram* unchanged = diagram;
  CHECK_STATUS(datamunge_causal_mediation_diagram(NULL, true, names, 2, -1, &unchanged), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mediation_diagram: need treatment, mediator and outcome names");
  CHECK_STATUS(datamunge_causal_mediation_diagram(NULL, true, names, 3, 7, &unchanged), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mediation_diagram: digits must be in [0, 6]");
  data.outcome_coefficients.size = 3;
  CHECK_STATUS(datamunge_causal_mediation_diagram(&data, true, names, 3, 2, &unchanged), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mediation_diagram: result has too few coefficients");
  CHECK(unchanged == diagram);
  CHECK_STATUS(datamunge_causal_mediation_diagram(&data, false, names, 3, 2, NULL), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_Diagram_free(diagram);

  diagram = NULL;
  CHECK_OK(datamunge_causal_mediation_diagram(&data, false, names, 3, 6, &diagram));
  if (diagram) {
    CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, &svg_size));
    CHECK(svg && strstr(svg, ">0.600000</text>"));
    CHECK(svg && !strstr(svg, "untreated"));
    datamunge_free(svg);
    datamunge_plot_Diagram_free(diagram);
  }
#if defined(FE_UPWARD) && defined(FE_TONEAREST)
  const int initial_rounding = fegetround();
  if (initial_rounding >= 0 && fesetround(FE_UPWARD) == 0) {
    data.direct_control.estimate = 0.125;
    diagram = NULL;
    CHECK_OK(datamunge_causal_mediation_diagram(&data, false, names, 3, 2, &diagram));
    CHECK(fegetround() == FE_UPWARD);
    CHECK(fesetround(initial_rounding) == 0);
    if (diagram) {
      CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, &svg_size));
      CHECK(svg && strstr(svg, "Natural direct effect ζ(0): 0.12  ["));
      datamunge_free(svg);
      datamunge_plot_Diagram_free(diagram);
    }
  }
#endif
  return check_finish();
}
