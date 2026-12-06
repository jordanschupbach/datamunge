/** @file splom_categorical_test.c
 *  @brief Checks discrete diagonal counts, empty levels and mosaic titles.
 */
#include <datamunge/plot/splom_categorical.h>
#include "../check.h"

int main(void) {
  const int a[] = {0,0,2,2,2}, b[] = {0,2,2,2,-1};
  const datamunge_text names[] = {{"north",5},{"unused",6},{"very long label",15}};
  const datamunge_plot_SplomCategory x = {a,names,3,{"x",1}}, y = {b,names,3,{"y",1}};
  const datamunge_plot_RGB colors[] = {{20,100,100,.75},{30,50,40,.75},{99,29,12,.75}};
  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(owner);
  CHECK_OK(datamunge_plot_splom_category(&plot,&x,5,colors));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(owner, &view);
  CHECK(view.n_series == 6 && !view.settings->show_grid);
  if (view.n_series == 6) {
    CHECK(view.series[0].y[2] == 2 && view.series[1].y[2] == 5);
    CHECK(view.series[1].color.r == 99 && !view.series[2].filled);
    CHECK_STR(view.series[5].label.data, "x");
  }
  datamunge_plot_RPlot_free(owner);

  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  plot = datamunge_plot_RPlot_builder(owner);
  CHECK_OK(datamunge_plot_splom_mosaic(&plot,&x,&y,5));
  datamunge_plot_RPlot_view(owner, &view);
  CHECK(view.n_x_tick_labels == 2 && view.n_y_tick_labels == 2);
  CHECK(view.n_series == 7);
  if (view.n_series == 7) {
    CHECK(view.series[0].filled && view.series[1].kind == DATAMUNGE_PLOT_KIND_LINE);
    CHECK_STR(view.series[6].label.data, "chi2 p=1.000");
  }
  if (view.n_y_tick_labels == 2) CHECK(view.y_tick_labels[1].size == 10);
  const datamunge_plot_SplomCategory empty = {b,names,3,{"y",1}};
  const datamunge_plot_SplomCategory nulls = {(const int[]){-1,-1,-1,-1,-1},names,3,{"missing",7}};
  CHECK_STATUS(datamunge_plot_splom_mosaic(&plot,&nulls,&empty,5), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Splom::panel: no complete rows for missing vs y");
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
