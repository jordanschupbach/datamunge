/** @file splom_distribution_test.c
 *  @brief Checks native density diagonals, histogram fallback, and both raincloud orientations.
 */
#include <datamunge/plot/splom_distribution.h>
#include "../check.h"

#include <math.h>

int main(void) {
  const double values[] = {0,2,4,9,9,NAN,24};
  const int ids[] = {0,0,0,2,2,0,-1};
  const datamunge_text labels[] = {{"low",3},{"empty",5},{"long level name",15}};
  const datamunge_plot_RGB colors[] = {{37,99,235,.75},{232,101,12,.75},{45,211,141,.75}};
  datamunge_plot_SplomDistribution column = {values,7,{"value",5},ids,3,colors,3,{11,22,33,1}};
  const datamunge_plot_SplomCategory category = {ids,labels,3,{"group",5}};
  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(owner);
  CHECK_OK(datamunge_plot_splom_distribution(&plot,&column,true,4));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(owner,&view);
  CHECK(view.n_series == 3);
  if (view.n_series == 3) {
    CHECK(view.series[0].filled && view.series[0].nx == 66);
    CHECK(view.series[1].kind == DATAMUNGE_PLOT_KIND_LINE && view.series[1].nx == 64);
    CHECK_NEAR(view.series[1].x[63],25.44,1e-12);
    CHECK_STR(view.series[2].label.data,"value");
  }
  datamunge_plot_RPlot_free(owner);

  const double constant[] = {5,5,5,5,5,NAN,5};
  column.values = constant;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  plot = datamunge_plot_RPlot_builder(owner);
  CHECK_OK(datamunge_plot_splom_distribution(&plot,&column,true,4));
  datamunge_plot_RPlot_view(owner,&view);
  CHECK(view.n_series == 2);
  if (view.n_series == 2) {
    CHECK(view.series[0].kind == DATAMUNGE_PLOT_KIND_BAR);
    CHECK(view.series[0].y[0] == 6);
    CHECK_NEAR(view.series[1].y[0],6.9,1e-12);
  }
  datamunge_plot_RPlot_free(owner);

  column.values = values;
  for (int vertical = 0; vertical <= 1; ++vertical) {
    CHECK_OK(datamunge_plot_RPlot_create(&owner));
    plot = datamunge_plot_RPlot_builder(owner);
    CHECK_OK(datamunge_plot_splom_raincloud(&plot,&category,&column,colors,vertical != 0));
    datamunge_plot_RPlot_view(owner,&view);
    CHECK(view.n_series == 11);
    if (view.n_series == 11) {
      CHECK(view.series[0].filled && view.series[0].nx == 66);
      CHECK(view.series[2].kind == DATAMUNGE_PLOT_KIND_SCATTER);
      const double* data = vertical ? view.series[2].y : view.series[2].x;
      CHECK(view.series[2].nx == 3 && data[0] == 0 && data[2] == 4);
      CHECK(view.series[5].nx == 4 && view.series[5].color.g == 211);
      CHECK(view.series[10].kind == DATAMUNGE_PLOT_KIND_SEGMENT && view.series[10].nx == 12);
    }
    if (vertical) CHECK(view.n_x_tick_labels == 3);
    else {
      CHECK(view.n_y_tick_labels == 3);
      if (view.n_y_tick_labels == 3) CHECK(view.y_tick_labels[2].size == 10);
    }
    datamunge_plot_RPlot_free(owner);
  }

  const int missing[] = {-1,-1,-1,-1,-1,-1,-1};
  column.groups = missing;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  plot = datamunge_plot_RPlot_builder(owner);
  CHECK_STATUS(datamunge_plot_splom_distribution(&plot,&column,true,4),DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),"Splom::panel: column value has no finite values");
  CHECK_OK(datamunge_plot_splom_distribution(&plot,&column,false,4));
  const datamunge_plot_SplomCategory empty = {missing,labels,3,{"empty",5}};
  CHECK_STATUS(datamunge_plot_splom_raincloud(&plot,&empty,&column,colors,true),DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),"Splom::panel: no complete rows for empty vs value");
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
