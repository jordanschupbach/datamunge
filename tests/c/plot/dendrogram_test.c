/** @file dendrogram_test.c
 *  @brief Tests native linkage, leaf order, cluster numbering and drawing.
 */
#include <datamunge/plot/dendrogram.h>
#include "../check.h"

#include <math.h>

int main(void) {
  const double matrix[] = {0, 8, 1, 9, 8, 0, 7, 2, 1, 7, 0, 6, 9, 2, 6, 0};
  const datamunge_cvec_f64 rows[] = {{matrix, 4, 1}, {matrix + 4, 4, 1},
      {matrix + 8, 4, 1}, {matrix + 12, 4, 1}};
  datamunge_plot_DendrogramMerge merges[3];
  CHECK_OK(datamunge_plot_average_linkage(NULL, 0, NULL));
  CHECK_STATUS(datamunge_plot_average_linkage(rows, 3, merges), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_plot_average_linkage(rows, 4, merges));
  CHECK(merges[0].left == 0 && merges[0].right == 2 && merges[0].height == 1);
  CHECK(merges[1].left == 1 && merges[1].right == 3 && merges[1].height == 2);
  CHECK(merges[2].left == 4 && merges[2].right == 5 && merges[2].height == 7.5);

  size_t out[4];
  CHECK_OK(datamunge_plot_dendrogram_order(NULL, 0, out));
  CHECK(out[0] == 0);
  CHECK_OK(datamunge_plot_dendrogram_order(merges, 3, out));
  CHECK(out[0] == 0 && out[1] == 2 && out[2] == 1 && out[3] == 3);
  CHECK_OK(datamunge_plot_cut_dendrogram(merges, 3, 2, out));
  CHECK(out[0] == 0 && out[1] == 1 && out[2] == 0 && out[3] == 1);
  CHECK_OK(datamunge_plot_cut_dendrogram(merges, 3, NAN, out));
  CHECK(out[0] == 0 && out[1] == 1 && out[2] == 2 && out[3] == 3);

  const datamunge_plot_DendrogramMerge invalid[] = {{0, 1, 1}, {0, 3, 2}};
  CHECK_STATUS(datamunge_plot_dendrogram_order(invalid, 2, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dendrogram: merges do not form a binary tree in merge order");

  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(owner);
  CHECK_STATUS(datamunge_plot_dendrogram(&plot, NULL, 0, NULL), DATAMUNGE_INVALID_ARGUMENT);
  const datamunge_text labels[] = {datamunge_text_of("a"), datamunge_text_of("b"),
      datamunge_text_of("c"), datamunge_text_of("d")};
  const datamunge_plot_RGB colors[] = {{1, 2, 3, .5}, {4, 5, 6, 1}};
  const datamunge_plot_DendrogramOptions options = {labels, 4, 2, true, colors, 2, {99, 98, 97, 1}};
  CHECK_OK(datamunge_plot_dendrogram(&plot, merges, 3, &options));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(owner, &scene);
  CHECK_STR(scene.x_label.data, "height");
  CHECK(scene.n_series == 3 && !scene.settings->show_grid);
  CHECK(scene.n_ablines == 1 && scene.ablines[0].vertical && scene.ablines[0].value == 2);
  if (scene.n_series == 3) {
    CHECK(scene.series[0].kind == DATAMUNGE_PLOT_KIND_SEGMENT && scene.series[0].color.r == 1);
    CHECK(scene.series[1].color.r == 4 && scene.series[2].color.r == 99);
  }
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
