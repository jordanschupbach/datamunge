/** @file sankey_test.c
 *  @brief Verifies flow widths, grouping, validation and alluvial counts.
 */
#include <datamunge/plot/sankey.h>
#include "../check.h"

int main(void) {
  const datamunge_text a[] = {datamunge_text_of("a"), datamunge_text_of("b")};
  const datamunge_text b[] = {datamunge_text_of("x"), datamunge_text_of("y")};
  const datamunge_plot_FlowStage stages[] = {{a, 2}, {b, 2}};
  const datamunge_plot_SankeyFlow flows[] = {{0, 1, 1, 4, 1}, {0, 0, 1, 1, SIZE_MAX}, {0, 0, 0, 3, SIZE_MAX}};
  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(owner);
  datamunge_plot_SankeyFlow bad = {SIZE_MAX, 0, 0, 1, SIZE_MAX};
  CHECK_STATUS(datamunge_plot_sankey(&builder, stages, 2, &bad, 1, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sankey: flow refers to a missing stage or node");
  CHECK_OK(datamunge_plot_sankey(&builder, stages, 2, flows, 3, NULL, 0));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(owner, &scene);
  CHECK(scene.settings->hide_axes && !scene.settings->show_grid && scene.n_series == 11);
  if (scene.n_series == 11) {
    const datamunge_plot_DataSeriesView* s = scene.series;
    const double width = s[1].y[0] - s[1].y[49];
    CHECK(s[0].nx == 50 && s[2].nx == 50);
    CHECK_NEAR(s[0].y[0] - s[0].y[49], 3 * width, 1e-12);
    CHECK_NEAR(s[2].y[0] - s[2].y[49], 4 * width, 1e-12);
    CHECK(s[2].color.r == 234 && s[7].color.r == 100);
  }
  datamunge_plot_RPlot_free(owner);

  const datamunge_text assignments_a[] = {a[1], a[0], a[1], a[0]};
  const datamunge_text assignments_b[] = {b[0], b[1], b[0], b[0]};
  const datamunge_plot_FlowStage assignments[] = {{assignments_a, 4}, {assignments_b, 4}};
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  builder = datamunge_plot_RPlot_builder(owner);
  CHECK_OK(datamunge_plot_alluvial(&builder, assignments, 2, a, 2));
  datamunge_plot_RPlot_view(owner, &scene);
  CHECK(scene.n_series == 13);
  if (scene.n_series == 13) CHECK_STR(scene.series[12].label.data, "b");
  CHECK_STATUS(datamunge_plot_alluvial(&builder, assignments, 1, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
