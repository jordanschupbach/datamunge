/** @file ggplot_groups_test.c
 *  @brief Tests sorted groups, null/NaN behavior, and discrete bar labels.
 */
#include <datamunge/plot/ggplot_groups.h>
#include "../check.h"

#include <math.h>

int main(void) {
  const double numbers[] = {2, -0.0, 2, 0.0, NAN, -1};
  const unsigned char valid[] = {1,1,1,1,0,1};
  datamunge_dstruct_ColumnView key = {0,6,numbers,NULL,NULL};
  datamunge_plot_GGGroups groups;
  CHECK_OK(datamunge_plot_gg_groups(&key, &groups));
  CHECK(groups.count == 3 && groups.offsets[3] == 5);
  CHECK(groups.rows[0] == 5 && groups.rows[1] == 1 && groups.rows[2] == 3);
  CHECK(groups.rows[3] == 0 && groups.rows[4] == 2);
  datamunge_plot_GGGroups_free(&groups);
  CHECK(groups.count == 0 && groups.rows == NULL);
  key.valid = valid;
  CHECK_STATUS(datamunge_plot_gg_groups(&key, &groups), DATAMUNGE_INVALID_ARGUMENT);

  const datamunge_text keys[] = {datamunge_text_n("a\0b",3), datamunge_text_of("a"),
      datamunge_text_n("a\0b",3),datamunge_text_of("β"),datamunge_text_of("")};
  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(owner);
  const datamunge_plot_RGB ink = {37,99,235,1};
  CHECK_OK(datamunge_plot_gg_bar(&builder, keys, 5, ink));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(owner, &view);
  CHECK(view.n_series == 1);
  if (view.n_series == 1) {
    CHECK(view.series[0].ny == 4 && view.series[0].bar_width == .9);
    CHECK(view.series[0].y[0] == 1 && view.series[0].y[1] == 1 && view.series[0].y[2] == 2);
  }
  const double heights[] = {8,4,1,-5,6};
  CHECK_OK(datamunge_plot_gg_col_labels(&builder, keys, heights, 5, ink));
  datamunge_plot_RPlot_view(owner, &view);
  CHECK(view.n_series == 2 && view.series[1].y[3] == -5);
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
