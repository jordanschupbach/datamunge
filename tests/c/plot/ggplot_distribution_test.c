/** @file ggplot_distribution_test.c
 *  @brief Tests native density/violin shape and shared unstyled histogram binning.
 */
#include <datamunge/plot/ggplot_distribution.h>
#include "../check.h"

#include <math.h>

int main(void) {
  const double observations[] = {1,99,0,99,-1};
  const datamunge_cvec_f64 sample = {observations+4,3,-2};
  const datamunge_plot_RGB ink = {37,99,235,1};
  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(owner);
  const double invalid[] = {0,NAN};
  CHECK_STATUS(datamunge_plot_density(&builder, datamunge_cvec_f64_of(invalid, 2), (datamunge_text){0}, ink),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_plot_violin(&builder, 0, sample, -1, ink), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_plot_density(&builder, sample, datamunge_text_of("curve"), ink));
  CHECK_OK(datamunge_plot_gg_density(&builder, sample, ink));
  CHECK_OK(datamunge_plot_violin(&builder, 3, sample, 2, ink));
  CHECK_OK(datamunge_plot_set_text(&builder, DATAMUNGE_PLOT_TITLE, datamunge_text_of("custom")));
  const double bins[] = {0,1,2};
  CHECK_OK(datamunge_plot_hist_layer(&builder, bins, 3, 2, datamunge_text_of("frequency"), ink));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(owner, &view);
  CHECK(view.n_series == 5);
  CHECK_STR(view.title.data, "custom");
  if (view.n_series == 5) {
    const datamunge_plot_DataSeriesView* s = view.series;
    CHECK(s[0].nx == 200 && s[0].x[0] < s[0].x[199]);
    CHECK_NEAR(s[0].y[0], s[0].y[199], 1e-14);
    CHECK(s[1].nx == 202 && s[1].y[0] == 0 && s[1].y[201] == 0);
    CHECK(s[2].stroke_width == 1.5 && s[0].stroke_width == 2);
    CHECK(s[3].nx == 400);
    for (size_t i = 0; i < 200; ++i) {
      CHECK_NEAR(s[3].x[i] + s[3].x[399-i], 6, 1e-14);
      CHECK(s[3].y[i] == s[3].y[399-i]);
    }
    CHECK(s[4].y[0] == 1 && s[4].y[1] == 2 && s[4].bar_width == 1);
  }
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
