/** @file graph_predictions_test.c
 *  @brief Checks automatic and fixed placement, edge filtering, and native node captions.
 */
#include <datamunge/plot/graph_predictions.h>
#include "../check.h"

#include <math.h>

int main(void) {
  const datamunge_plot_GraphNode nodes[] = {{datamunge_text_of("a"), 0, 0, .9},
      {datamunge_text_of("b"), 1, 0, .6}, {datamunge_text_of("c"), -1, -1, NAN}};
  const datamunge_plot_GraphEdge edges[] = {{0, 1, .75}, {1, 0, .25}, {2, 2, 1}, {0, 2, .05}};
  const datamunge_plot_DiagramPoint pos[] = {{0, 0}, {1, 0}, {0, 1}};
  const datamunge_plot_GraphPredictionOptions options = {.positions = pos, .n_positions = 3, .min_weight = .1, .max_edge_width = 7};
  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(owner);
  CHECK_OK(datamunge_plot_graph_predictions(&plot, nodes, 3, edges, 4, &options));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(owner, &scene);
  CHECK(scene.settings->hide_axes);
  CHECK_STR(scene.subtitle.data, "1 of 2 labelled nodes right; 3 edges with weight ≥ 0.1");
  size_t loops = 0, mistakes = 0, filtered = 0;
  for (size_t i = 0; i < scene.n_series; ++i) {
    const datamunge_plot_DataSeriesView* s = &scene.series[i];
    loops += s->kind == DATAMUNGE_PLOT_KIND_LINE && s->nx == 41;
    if (s->kind == DATAMUNGE_PLOT_KIND_TEXT && s->label.size) {
      mistakes += !strcmp(s->label.data, "b: 0 (0.60) (true 1)");
      filtered += !strcmp(s->label.data, "0.05");
    }
  }
  CHECK(loops == 1 && mistakes == 1 && filtered == 0);
  datamunge_plot_RPlot_free(owner);

  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  plot = datamunge_plot_RPlot_builder(owner);
  const datamunge_plot_GraphEdge invalid = {0, 4, .3};
  CHECK_STATUS(datamunge_plot_graph_predictions(&plot, nodes, 3, &invalid, 1, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_graph_predictions: edge to a missing node");
  CHECK_OK(datamunge_plot_graph_predictions(&plot, nodes, 3, edges, 4, NULL));
  datamunge_plot_RPlot_view(owner, &scene);
  CHECK_STR(scene.subtitle.data, "1 of 2 labelled nodes right; 4 edges with weight ≥ 0");
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
