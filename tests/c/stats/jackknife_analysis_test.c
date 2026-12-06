/** @file jackknife_analysis_test.c
 *  @brief Named jackknife statistics, strided views, and native graphics.
 */
#include "../check.h"
#include <datamunge/base/alloc.h>
#include <datamunge/stats/jackknife_analysis.h>

int main(void) {
  const double sample[] = {4, 2, 1};
  datamunge_stats_SampleStatistic callback = NULL;
  double value = 0;
  CHECK_OK(datamunge_stats_jackknife_statistic(DATAMUNGE_STATS_JACKKNIFE_MEAN, &callback));
  CHECK_OK(callback(sample, 3, &value, NULL));
  CHECK_NEAR(value, 7. / 3, 1e-15);
  CHECK_OK(datamunge_stats_jackknife_statistic(DATAMUNGE_STATS_JACKKNIFE_POPULATION_VAR, &callback));
  CHECK_OK(callback(sample, 3, &value, NULL));
  CHECK_NEAR(value, 14. / 9, 1e-15);
  CHECK_OK(callback(sample, 1, &value, NULL));
  CHECK(value == 0);
  CHECK_OK(callback(NULL, 0, &value, NULL));
  CHECK(isnan(value) && !signbit(value));
  CHECK_OK(datamunge_stats_jackknife_statistic(DATAMUNGE_STATS_JACKKNIFE_SAMPLE_VAR, &callback));
  CHECK_OK(callback(sample, 3, &value, NULL));
  CHECK_NEAR(value, 7. / 3, 1e-15);
  CHECK_OK(datamunge_stats_jackknife_statistic(DATAMUNGE_STATS_JACKKNIFE_MEDIAN, &callback));
  CHECK_OK(callback(sample, 3, &value, NULL));
  CHECK(value == 2);
  CHECK_STATUS(datamunge_stats_jackknife_statistic(999, &callback), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!callback);

  datamunge_stats_JackknifeResult result = {0};
  CHECK_OK(datamunge_stats_jackknife_statistic(DATAMUNGE_STATS_JACKKNIFE_MEAN, &callback));
  const double ordered[] = {1, 2, 4};
  CHECK_OK(datamunge_stats_jackknife(ordered, 3, callback, NULL, &result));
  const datamunge_cvec_f64 x = {sample + 2, 3, -1};
  const datamunge_cvec_f64 loo = datamunge_cvec_f64_of(result.leave_one_out, result.n);
  const datamunge_cvec_f64 pseudo = datamunge_cvec_f64_of(result.pseudo_values, result.n);
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_STATUS(datamunge_stats_jackknife_deletion_diagram(x, result.estimate, loo, pseudo, 2, 2, &diagram),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(!diagram);
  CHECK_STATUS(datamunge_stats_jackknife_deletion_diagram(x, result.estimate, loo, pseudo, 3, 3, &diagram),
      DATAMUNGE_OUT_OF_RANGE);
  CHECK_OK(datamunge_stats_jackknife_deletion_diagram(x, result.estimate, loo, pseudo, 2, 3, &diagram));
  CHECK(datamunge_plot_Diagram_item_count(diagram) == 5);
  char* svg = NULL;
  size_t bytes = 0;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, &bytes));
  CHECK(bytes > 0);
  CHECK_CONTAINS(svg, "Delete index 2: value 4");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_jackknife_influence_plot(&builder, x, result.estimate, loo, 3));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_series == 1 && view.n_ablines == 1);
  CHECK(view.y_label.size == strlen("actual leave-one-out statistic") &&
        memcmp(view.y_label.data, "actual leave-one-out statistic", view.y_label.size) == 0);
  if (view.n_series == 1) {
    CHECK(view.series[0].x[0] == 1);
    CHECK(view.series[0].y[0] == 3);
    CHECK(view.series[0].x[2] == 4);
  }
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_JackknifeResult_free(&result);
  return check_finish();
}
