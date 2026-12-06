/** @file ggplot_test.c
 *  @brief Checks native facet planning, panel replay and smoothing.
 */
#include <datamunge/plot/ggplot.h>
#include "../check.h"

static datamunge_status named_number(double value, void* user, datamunge_text_buffer* out) {
  (void)user;
  datamunge_text_appendf(out, "group %g", value);
  return DATAMUNGE_OK;
}

static datamunge_status alternative_fit(const double* x, const double* y, size_t count,
    const double* at, double* fit, void* user) {
  size_t* calls = user;
  ++*calls;
  CHECK(count == 3 && x[0] == 3 && y[0] == 6);
  CHECK(at[0] == 1 && at[1] == 3);
  fit[0] = 1;
  fit[1] = 5;
  return DATAMUNGE_OK;
}

int main(void) {
  const double x[] = {3,2,1,3,2,1}, y[] = {6,3,2,9,6,2}, group[] = {2,1,2,1,2,1};
  const datamunge_plot_GGColumn columns[] = {
    {{"x",1},{0,6,x,NULL,NULL}}, {{"y",1},{0,6,y,NULL,NULL}}, {{"g",1},{0,6,group,NULL,NULL}}
  };
  const datamunge_plot_GGFrame frame = {columns,3,6};
  const datamunge_plot_RGB ink = {10,20,30,1};
  const datamunge_plot_GGLayer layers[] = {
    {DATAMUNGE_PLOT_GG_POINT,ink,3,0,{0},{0}}, {DATAMUNGE_PLOT_GG_SMOOTH,ink,0,0,{0},{0}},
    {DATAMUNGE_PLOT_GG_HISTOGRAM,ink,0,2,{0},{0}}
  };
  datamunge_plot_GGSpec spec = {0};
  spec.x = columns[0].name;
  spec.y = columns[1].name;
  spec.group = columns[2].name;
  spec.layers = layers;
  spec.n_layers = 3;
  spec.theme = DATAMUNGE_PLOT_GG_CLASSIC;
  datamunge_plot_GGFacets facets;
  CHECK_OK(datamunge_plot_gg_facets(&frame, spec.group, 0, named_number, NULL, &facets));
  CHECK(facets.groups.count == 2 && facets.rows == 1 && facets.cols == 2);
  if (facets.groups.count == 2) {
    CHECK(facets.groups.offsets[1] == 3 && facets.groups.offsets[2] == 6);
    CHECK(facets.groups.rows[0] == 1 && facets.groups.rows[1] == 3 && facets.groups.rows[2] == 5);
    CHECK(facets.labels[0].size == 7 && memcmp(facets.labels[0].data,"group 1",7) == 0);
    CHECK(facets.labels[1].size == 7 && memcmp(facets.labels[1].data,"group 2",7) == 0);
  }
  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(owner);
  CHECK_OK(datamunge_plot_gg_panel(&plot, &frame, NULL, 6, &spec, datamunge_text_of("whole")));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(owner, &view);
  CHECK_STR(view.title.data,"whole");
  CHECK_STR(view.x_label.data,"x");
  CHECK(view.n_series == 5 && !view.settings->show_grid && view.settings->axis_color.r == 17);
  if (view.n_series == 5) {
    CHECK_STR(view.series[0].label.data,"1");
    CHECK_STR(view.series[1].label.data,"2");
    CHECK(view.series[0].color.r == 248 && view.series[1].color.r == 124);
    CHECK_NEAR(view.series[3].y[0], 8.0/3.0, 1e-12);
    CHECK_NEAR(view.series[3].y[1], 20.0/3.0, 1e-12);
    CHECK(view.series[4].kind == DATAMUNGE_PLOT_KIND_BAR);
  }
  datamunge_plot_RPlot_free(owner);

  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  plot = datamunge_plot_RPlot_builder(owner);
  spec.layers = layers + 1;
  spec.n_layers = 1;
  spec.smooth = alternative_fit;
  size_t calls = 0;
  spec.user = &calls;
  const size_t second_facet = facets.groups.offsets[1];
  CHECK_OK(datamunge_plot_gg_panel(&plot, &frame, facets.groups.rows + second_facet, 3, &spec,
      facets.labels[1]));
  datamunge_plot_RPlot_view(owner, &view);
  CHECK(view.n_series == 1 && calls == 1);
  CHECK_STR(view.title.data,"group 2");
  if (view.n_series == 1) CHECK(view.series[0].y[0] == 1 && view.series[0].y[1] == 5);
  const size_t invalid[] = {6};
  CHECK_STATUS(datamunge_plot_gg_panel(&plot, &frame, invalid, 1, &spec, (datamunge_text){0}),
      DATAMUNGE_OUT_OF_RANGE);
  datamunge_plot_RPlot_free(owner);
  datamunge_plot_GGFacets_free(&facets);
  CHECK(facets.labels == NULL && facets.groups.count == 0);
  return check_finish();
}
