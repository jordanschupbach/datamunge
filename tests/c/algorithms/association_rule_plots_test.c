#include <datamunge/algorithms/association_rule_plots.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

static int text_eq(datamunge_text text, const char* expected) {
  return text.size == strlen(expected) &&
         (!text.size || memcmp(text.data, expected, text.size) == 0);
}

int main(void) {
  const size_t         a[] = {0}, ac_backwards[] = {2, 0}, c[] = {2}, b[] = {1}, d[] = {3};
  const datamunge_text names[] = {
      datamunge_text_of("a"),
      datamunge_text_of("b"),
      datamunge_text_of("c"),
      datamunge_text_of("d")};
  datamunge_algorithms_AssociationRule rules[] = {
      {datamunge_cvec_sz_of(a, 1), datamunge_cvec_sz_of(b, 1), 4, 0.8, 3.0},
      {{ac_backwards + 1, 2, -1}, datamunge_cvec_sz_of(b, 1), 2, 0.9, 3.0},
      {datamunge_cvec_sz_of(c, 1), datamunge_cvec_sz_of(d, 1), 5, 0.5, 1.2}};
  const datamunge_algorithms_RulePlotInput input = {rules, 3, names, 4};

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(
      datamunge_algorithms_plot_rule_scatter(&builder, input, 0, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_algorithms_plot_rule_scatter(&builder, input, 10, 2));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(text_eq(view.subtitle, "3 rules; lift 1.2 to 3; highest: {a} => {b} (3)"));
  CHECK(view.n_series > 3 && view.series[0].nx == 3 && view.series[0].n_point_colors == 3);
  CHECK(view.series[0].x[0] == 0.5 && view.series[0].x[1] == 0.2 && view.series[0].x[2] == 0.4);
  CHECK(text_eq(view.series[1].label, "  1") && view.series[1].x[0] == 0.4);
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_algorithms_plot_rule_matrix(&builder, input, 1));
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(text_eq(
      view.subtitle,
      "3 rules: 2 consequents × 1 antecedent items (of 2); colour = max lift, text = rules"));
  CHECK(view.n_x_tick_labels == 1 && text_eq(view.x_tick_labels[0], "a"));
  bool cell_count = false;
  for (size_t i = 0; i < view.n_series; ++i)
    if (view.series[i].kind == DATAMUNGE_PLOT_KIND_TEXT && text_eq(view.series[i].label, "2"))
      cell_count = true;
  CHECK(cell_count);
  datamunge_plot_RPlot_free(plot);

  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_algorithms_rule_graph(input, 1, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, ">lift 3.00<");
  CHECK_CONTAINS(svg, ">a<");
  CHECK(!strstr(svg, ">c<") && !strstr(svg, ">1.20<"));
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram       = NULL;
  rules[0].lift = NAN;
  CHECK_OK(datamunge_algorithms_rule_graph(input, 1, &diagram));
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, ">c<");
  CHECK_CONTAINS(svg, ">lift 3.00<");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram             = NULL;
  const size_t bad[]  = {99};
  rules[2].consequent = datamunge_cvec_sz_of(bad, 1);
  CHECK_STATUS(datamunge_algorithms_rule_graph(input, 1, &diagram), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "association rule plots: item id without a label");
  CHECK(!diagram);
  return check_finish();
}
