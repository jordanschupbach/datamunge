/** @file splom_numeric_test.c
 *  @brief Checks complete cases, layer order, colors and fallback scatter.
 */
#include <datamunge/plot/splom_numeric.h>
#include "../check.h"

#include <math.h>

int main(void) {
  const double x[] = {0,0,1,1,2,2,3,3,4,4,NAN,20};
  const double y[] = {0,3,2,4,5,8,4,1,7,9,20,NAN};
  const int group[] = {0,1,0,1,0,1,0,1,0,1,0,1};
  const datamunge_plot_RGB palette[] = {{80,60,20,.5},{30,129,44,1}};
  datamunge_plot_SplomPairs pairs = {x,y,12,{"x",1},{"y",1},group,2,palette,2,NULL,0,{37,99,235,1},2.5};
  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(owner);
  CHECK_STATUS(datamunge_plot_splom_smooth(&plot, &pairs, 0, .95), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_plot_splom_smooth(&plot, &pairs, .75, .95));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(owner, &view);
  CHECK(view.n_series >= 6);
  if (view.n_series >= 6) {
    CHECK(view.series[0].filled && view.series[0].nx == 128);
    CHECK_NEAR(view.series[0].color.alpha, .09, 1e-14);
    CHECK(view.series[2].kind == DATAMUNGE_PLOT_KIND_SCATTER);
    CHECK(view.series[2].nx == 5 && view.series[2].x[4] == 4);
    CHECK(view.series[3].color.g == 129);
  }
  double range[2];
  datamunge_plot_splom_range(x, 12, range);
  CHECK_NEAR(range[0], -1.2, 1e-14);
  CHECK_NEAR(range[1], 21.2, 1e-14);
  datamunge_plot_RPlot_free(owner);

  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  plot = datamunge_plot_RPlot_builder(owner);
  CHECK_OK(datamunge_plot_splom_contours(&plot, &pairs));
  datamunge_plot_RPlot_view(owner, &view);
  CHECK(view.n_series == 8);
  if (view.n_series == 8) {
    CHECK(view.series[0].kind == DATAMUNGE_PLOT_KIND_SEGMENT);
    CHECK(view.series[3].color.r == palette[0].r && view.series[7].color.g == palette[1].g);
  }
  datamunge_plot_RPlot_free(owner);

  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  plot = datamunge_plot_RPlot_builder(owner);
  pairs.count = 4;
  CHECK_OK(datamunge_plot_splom_contours(&plot, &pairs));
  datamunge_plot_RPlot_view(owner, &view);
  CHECK(view.n_series == 2);
  if (view.n_series == 2) CHECK(view.series[1].kind == DATAMUNGE_PLOT_KIND_SCATTER && view.series[1].nx == 2);
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
