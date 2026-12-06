/** @file correlation_plot_test.c
 *  @brief Checks clustered ordering, significance crosses, glyphs and native drawing.
 */
#include <datamunge/plot/correlation_plot.h>
#include "../check.h"

int main(void) {
  const double r[] = {1,0,.9, 0,1,0, .9,0,1}, p[] = {0,.6,.03, .5,0,.06, .03,.08,0};
  const datamunge_cvec_f64 rows[] = {{r,3,1},{r+3,3,1},{r+6,3,1}};
  const datamunge_cvec_f64 probs[] = {{p,3,1},{p+3,3,1},{p+6,3,1}};
  size_t order[3];
  CHECK_OK(datamunge_plot_correlation_order(rows, 3, true, order));
  CHECK(order[0] == 1 && order[1] == 0 && order[2] == 2);
  CHECK_OK(datamunge_plot_correlation_order(NULL, 3, false, order));
  CHECK(order[0] == 0 && order[1] == 1 && order[2] == 2);

  const datamunge_text names[] = {datamunge_text_of("a"),datamunge_text_of("b"),datamunge_text_of("c")};
  const datamunge_plot_CorrelationPlotOptions options = {DATAMUNGE_PLOT_CORRELATION_NUMBER,true,probs,3,.05,true,false};
  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(owner);
  CHECK_STATUS(datamunge_plot_correlation_plot(&builder, rows, 3, names, 2, &options), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_plot_correlation_plot(&builder, rows, 3, names, 3, &options));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(owner, &scene);
  CHECK(scene.n_series == 14 && !scene.settings->show_grid);
  if (scene.n_series == 14) {
    CHECK(scene.series[12].nx == 16 && scene.series[13].nx == 8);
    CHECK_STR(scene.series[1].label.data, "1");
  }
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
