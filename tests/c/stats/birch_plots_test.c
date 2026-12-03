/* C tests for stats/birch_plots.h. */
#include <datamunge/stats/birch_plots.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const size_t none = SIZE_MAX;
  /* Two root entries; the first holds two leaves, the second one. */
  const datamunge_stats_BirchTreeEntry e[5] = {
      {0, none, 0, none}, {1, 0, 1, 0}, {1, 0, 1, 1}, {0, none, 0, none}, {1, 3, 1, 2}};
  const size_t counts[5] = {2, 1, 1, 1, 1};
  const size_t labels[3] = {0, 1, 0};
  datamunge_stats_BirchTreeEntry bad[2] = {{0, 1, 1, 0}, {0, none, 1, 1}};
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_birch_tree(&b, e, counts, 5, NULL, 0));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "BIRCH cluster-feature tree"));
  CHECK(text_is(v.subtitle, "height 2; 5 entries; 3 leaf subclusters holding 3 observations (largest 1, median 1)"));
  CHECK(v.n_series == 11); /* 5 edges, then one disc layer each: root, 2 inner entries, 3 leaves */
  /* Root at the mean of its entries' x: inner entries at 0.5 and 2. */
  CHECK_NEAR(v.series[0].x[0], 1.25, 0);
  CHECK_NEAR(v.series[0].x[1], 0.5, 0);
  CHECK(text_is(v.series[5].label, "root") && v.series[5].y[0] == 0);
  CHECK(text_is(v.series[6].label, "inner entries") && v.series[7].label.size == 0);
  CHECK(text_is(v.series[8].label, "leaf subclusters") && v.series[8].nx == 1 && v.series[8].y[0] == -2);
  CHECK(v.n_y_tick_labels == 3 && text_is(v.y_tick_labels[1], "level 1") && text_is(v.y_tick_labels[2], "leaf entries"));
  CHECK(!v.settings->show_grid && v.settings->x_min == -1 && v.settings->x_max == 3);
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_birch_tree(&b, e, counts, 5, labels, 3));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 11);
  CHECK(text_is(v.series[8].label, "cluster 1") && v.series[9].label.size == 0 && v.series[9].x[0] == 2);
  CHECK(text_is(v.series[10].label, "cluster 2") && v.series[10].x[0] == 1);
  CHECK_STATUS(datamunge_stats_plot_birch_tree(&b, e, counts, 0, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_birch_tree: no entries");
  CHECK_STATUS(datamunge_stats_plot_birch_tree(&b, e, counts, 5, labels, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_birch_tree: one label per leaf subcluster");
  CHECK_STATUS(datamunge_stats_plot_birch_tree(&b, bad, counts, 2, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_birch_tree: parents must precede their children");
  CHECK_STATUS(datamunge_stats_plot_birch_tree(&b, e, counts, 1, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_birch_tree: no leaf subclusters");
  bad[0].parent = none, bad[1].leaf_index = 5;
  CHECK_STATUS(datamunge_stats_plot_birch_tree(&b, bad, counts, 2, labels, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_birch_tree: leaf index out of range");
  datamunge_plot_RPlot_free(plot);
  return check_finish();
}
