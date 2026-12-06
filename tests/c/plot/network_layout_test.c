/** @file network_layout_test.c
 *  @brief Tests native circular, layered and seeded force graph layouts and edge rendering.
 */
#include <datamunge/plot/network_layout.h>
#include "../check.h"

#include <math.h>

int main(void) {
  const double edges[] = {0, 1, -.25, 0, 0, 2, 0, 0, 0};
  const datamunge_cvec_f64 rows[] = {{edges, 3, 1}, {edges + 3, 3, 1}, {edges + 6, 3, 1}};
  datamunge_plot_DiagramPoint out[3], again[3];
  CHECK_OK(datamunge_plot_network_layout(rows, 3, DATAMUNGE_PLOT_NETWORK_CIRCULAR, 7, 0, out));
  CHECK(out[0].x == 1 && out[0].y == 0);
  CHECK_NEAR(hypot(out[1].x, out[1].y), 1, 1e-14);
  CHECK(out[1].y > 0 && out[2].y < 0);
  CHECK_OK(datamunge_plot_network_layout(rows, 3, DATAMUNGE_PLOT_NETWORK_LAYERED, 0, 0, out));
  CHECK(out[0].x == 0 && out[1].x == 1 && out[2].x == 2);
  CHECK_OK(datamunge_plot_network_layout(rows, 3, DATAMUNGE_PLOT_NETWORK_FORCE, 7, 23, out));
  CHECK_OK(datamunge_plot_network_layout(rows, 3, DATAMUNGE_PLOT_NETWORK_FORCE, 7, 23, again));
  double x = 0, y = 0, furthest = 0;
  for (size_t i = 0; i < 3; ++i) {
    CHECK(out[i].x == again[i].x && out[i].y == again[i].y);
    x += out[i].x;
    y += out[i].y;
    if (furthest < fabs(out[i].x)) furthest = fabs(out[i].x);
    if (furthest < fabs(out[i].y)) furthest = fabs(out[i].y);
  }
  CHECK_NEAR(x, 0, 1e-12);
  CHECK_NEAR(y, 0, 1e-12);
  CHECK(furthest == 1);
  const double cycle[] = {0, 1, 1, 0};
  const datamunge_cvec_f64 cyclic[] = {{cycle, 2, 1}, {cycle + 2, 2, 1}};
  CHECK_STATUS(datamunge_plot_network_layout(cyclic, 2, DATAMUNGE_PLOT_NETWORK_LAYERED, 0, 0, out),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "network_layout: layered layout needs an acyclic graph");
  CHECK_STATUS(datamunge_plot_network_layout(rows, 2, DATAMUNGE_PLOT_NETWORK_FORCE, 0, 0, out),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_plot_network_layout(NULL, 0, DATAMUNGE_PLOT_NETWORK_FORCE, 0, 0, NULL));

  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(owner);
  const datamunge_plot_NetworkOptions options = {.layout = DATAMUNGE_PLOT_NETWORK_CIRCULAR, .max_edge_width = 5, .signed_colors = true};
  CHECK_OK(datamunge_plot_network_plot(&plot, rows, 3, &options));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(owner, &scene);
  CHECK(scene.settings->hide_axes && !scene.settings->show_grid);
  CHECK(scene.n_series == 7);
  if (scene.n_series == 7) {
    CHECK(scene.series[0].kind == DATAMUNGE_PLOT_KIND_SEGMENT);
    CHECK(scene.series[1].color.r == 220);
    CHECK(scene.series[3].kind == DATAMUNGE_PLOT_KIND_SCATTER && scene.series[3].n_point_colors == 3);
    CHECK_STR(scene.series[6].label.data, "3");
  }
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
