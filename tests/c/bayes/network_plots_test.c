/** @file network_plots_test.c
 *  @brief Native table diagram and marginal plot scene checks.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/network_plots.h>

#include "../check.h"

#include <fenv.h>

/** @brief Makes a two-node network with exactly representable root probabilities. */
static datamunge_bayes_DiscreteBayesianNetwork* fixture(void) {
  datamunge_causal_DAG* graph = NULL;
  const datamunge_causal_DagEdge edge[] = {{0, 1}};
  CHECK_OK(datamunge_causal_DAG_create(2, edge, 1, &graph));
  const size_t counts[] = {2, 2};
  const double root[] = {.125, .875}, child[] = {.75, .25, .25, .75};
  const datamunge_cvec_f64 tables[] = {{root, 2, 1}, {child, 4, 1}};
  datamunge_bayes_DiscreteBayesianNetwork* net = NULL;
  if (graph)
    CHECK_OK(datamunge_bayes_DiscreteBayesianNetwork_create(graph, datamunge_cvec_sz_of(counts, 2), tables, 2, &net));
  datamunge_causal_DAG_free(graph);
  return net;
}

int main(void) {
  datamunge_bayes_DiscreteBayesianNetwork* network = fixture();
  if (!network) return check_finish();
  const datamunge_text names[] = {{"Rain", 4}, {"Wet", 3}};
  const datamunge_text states[] = {{"dry", 3}, {"yes", 3}};
  const datamunge_bayes_StateNames labels[] = {{states, 2}, {states, 2}};
  const datamunge_plot_DiagramPoint positions[] = {{0, 0}, {6, 0}};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_bayes_network_diagram(network, positions, 2, names, 2, labels, 2, 2, &diagram));
  if (diagram) {
    CHECK(datamunge_plot_Diagram_item_count(diagram) == 3);
    char* svg = NULL;
    CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
    if (svg) {
      CHECK_CONTAINS(svg, "0.12  0.88");
      CHECK_CONTAINS(svg, "Rain=dry: 0.75  0.25");
      CHECK_CONTAINS(svg, "Rain=yes: 0.25  0.75");
      CHECK_CONTAINS(svg, "P(=dry)");
      CHECK_CONTAINS(svg, "rgb(240,253,244)");
    }
    datamunge_free(svg);
  }
  datamunge_plot_Diagram* unchanged = diagram;
  CHECK_STATUS(datamunge_bayes_network_diagram(network, positions, 1, names, 2, labels, 2, 2, &unchanged),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_bayes_network_diagram(network, positions, 2, names, 2, labels, 2, 7, &unchanged),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_bayes_network_diagram(network, positions, 2, names, 2, labels, 1, 2, &unchanged),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK(unchanged == diagram);
  datamunge_plot_Diagram_free(diagram);

  const int initial_rounding = fegetround();
  if (initial_rounding >= 0 && fesetround(FE_UPWARD) == 0) {
    diagram = NULL;
    CHECK_OK(datamunge_bayes_network_diagram(network, positions, 2, names, 2, NULL, 0, 2, &diagram));
    CHECK(fegetround() == FE_UPWARD);
    char* svg = NULL;
    if (diagram) CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
    if (svg) CHECK_CONTAINS(svg, "0.12  0.88");
    datamunge_free(svg);
    datamunge_plot_Diagram_free(diagram);
    CHECK(fesetround(initial_rounding) == 0);
  }

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    const datamunge_bayes_DiscreteAssignment observed[] = {{1, 1}};
    const datamunge_bayes_DiscreteAssignment set[] = {{0, 0}};
    const datamunge_bayes_DiscreteAssignment contradiction[] = {{1, 0}};
    CHECK_STATUS(datamunge_bayes_plot_network_marginals(&builder, network, names, 2, observed, 1, contradiction, 1,
                                                       labels, 2), DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "Evidence contradicts intervention");
    datamunge_plot_PlotView view;
    datamunge_plot_RPlot_view(plot, &view);
    CHECK(view.n_series == 0);
    CHECK_OK(datamunge_bayes_plot_network_marginals(&builder, network, names, 2, observed, 1, set, 1, labels, 2));
    datamunge_plot_RPlot_view(plot, &view);
    CHECK_STR(view.title.data, "Marginal distributions");
    CHECK_STR(view.subtitle.data, "grey: no evidence; blue: given Wet = yes; setting Rain = dry");
    CHECK(view.n_y_tick_positions == 0 && view.n_y_tick_labels == 4);
    if (view.n_y_tick_labels == 4) {
      CHECK_STR(view.y_tick_labels[3].data, "Rain = dry");
      CHECK_STR(view.y_tick_labels[0].data, "Wet = yes");
    }
    CHECK(view.n_series == 6);
    if (view.n_series >= 2) {
      CHECK(view.series[0].kind == DATAMUNGE_PLOT_KIND_SEGMENT && view.series[1].kind == DATAMUNGE_PLOT_KIND_SEGMENT);
      CHECK(view.series[0].nx == 8 && view.series[1].nx == 8);
      if (view.series[0].nx == 8 && view.series[1].nx == 8) {
        CHECK_NEAR(view.series[0].x[1], .125, 1e-12);
        CHECK_NEAR(view.series[0].x[7], .6875, 1e-12);
        CHECK_NEAR(view.series[1].x[1], 1, 1e-12);
        CHECK_NEAR(view.series[1].x[7], 1, 1e-12);
      }
    }
    CHECK(view.n_ablines == 1);
    if (view.n_ablines == 1) CHECK(view.ablines[0].value == 1.5);
    CHECK(view.settings->has_x_limits && view.settings->x_max == 1.12);
  }
  datamunge_plot_RPlot_free(plot);
  datamunge_bayes_DiscreteBayesianNetwork_free(network);
  return check_finish();
}
