/** @file ggplot_paths_test.c
 *  @brief Checks stable order, area closure and shared ribbon permutations.
 */
#include <datamunge/plot/ggplot_paths.h>
#include "../check.h"

int main(void) {
  const double x[] = {2,1,1,0}, y[] = {20,11,12,1}, upper[] = {21,12,13,2};
  const datamunge_plot_RGB ink = {37,99,235,1};
  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(owner);
  CHECK_OK(datamunge_plot_gg_line(&builder, x, y, 4, datamunge_text_of("stable"), ink, 1.5));
  CHECK_OK(datamunge_plot_gg_area(&builder, x, y, 4, ink));
  CHECK_OK(datamunge_plot_gg_ribbon(&builder, x, y, upper, 4, ink));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(owner, &view);
  CHECK(view.n_series == 3);
  if (view.n_series == 3) {
    const datamunge_plot_DataSeriesView* s = view.series;
    CHECK(s[0].y[1] == 11 && s[0].y[2] == 12);
    CHECK(s[1].nx == 6 && s[1].y[0] == 0 && s[1].y[5] == 0);
    CHECK(s[2].nx == 8 && s[2].y[1] == 12 && s[2].y[2] == 13 && s[2].y[5] == 12 && s[2].y[6] == 11);
  }
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
