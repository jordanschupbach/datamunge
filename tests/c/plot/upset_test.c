/** @file upset_test.c
 *  @brief Verifies stable intersection counts and native UpSet drawing.
 */
#include <datamunge/plot/upset.h>
#include "../check.h"

int main(void) {
  const uint8_t flags[] = {0,2,1, 1,0,1, 0,1,3, 0,0,0, 1,0,1, 1,1,1};
  datamunge_cvec_u8 rows[6];
  for (size_t i = 0; i < 6; ++i) rows[i] = datamunge_cvec_u8_of(flags + 3*i, 3);
  datamunge_plot_UpsetIntersections out;
  CHECK_OK(datamunge_plot_upset_intersections(rows, 6, &out));
  CHECK(out.width == 3 && out.count == 3);
  if (out.count == 3) {
    CHECK(out.counts[0] == 2 && out.counts[1] == 2 && out.counts[2] == 1);
    CHECK(out.members[0] == 0 && out.members[1] == 1 && out.members[2] == 1);
    CHECK(out.members[3] == 1 && out.members[4] == 0 && out.members[5] == 1);
  }
  datamunge_plot_upset_intersections_free(&out);
  CHECK(out.members == NULL && out.count == 0);
  const datamunge_cvec_u8 reversed[] = {{flags + 2, 3, -1}, {flags + 8, 3, -1}};
  CHECK_OK(datamunge_plot_upset_intersections(reversed, 2, &out));
  CHECK(out.count == 1 && out.counts[0] == 2);
  datamunge_plot_upset_intersections_free(&out);
  rows[5].size = 2;
  CHECK_STATUS(datamunge_plot_upset_intersections(rows, 6, &out), DATAMUNGE_INVALID_ARGUMENT);
  rows[5].size = 3;

  const datamunge_text names[] = {datamunge_text_of("A"),datamunge_text_of("B"),datamunge_text_of("C")};
  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(owner);
  CHECK_OK(datamunge_plot_upset_plot(&builder, rows, 6, names, 3, 1));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(owner, &scene);
  CHECK(scene.settings->hide_axes && scene.n_series == 14);
  if (scene.n_series == 14) {
    CHECK_STR(scene.series[1].label.data, "2");
    CHECK(scene.series[3].kind == DATAMUNGE_PLOT_KIND_SEGMENT);
    CHECK_STR(scene.series[12].label.data, "5");
  }
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
