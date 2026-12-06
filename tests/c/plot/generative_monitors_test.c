/** @file generative_monitors_test.c
 *  @brief Checks rolling means, GAN metrics, and epoch sample summaries.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/generative_monitors.h>
#include "../check.h"

#include <math.h>
#include <string.h>

int main(void) {
  const double padded[] = {1, 0, 3, 0, 5};
  const datamunge_cvec_f64 values = {padded, 3, 2};
  double average[3];
  CHECK_OK(datamunge_plot_moving_average(values, 2, average));
  CHECK(average[0] == 1 && average[1] == 2 && average[2] == 4);
  CHECK_OK(datamunge_plot_moving_average(values, 7, average));
  CHECK(average[0] == 1 && average[1] == 2 && average[2] == 3);
  CHECK_STATUS(datamunge_plot_moving_average(values, 0, average), DATAMUNGE_INVALID_ARGUMENT);

  const double d[] = {1.4, 1.2}, g[] = {.7, .9}, steps[] = {1, 2}, scores[] = {12, 10};
  datamunge_plot_RPlot* plots[2];
  CHECK_OK(datamunge_plot_RPlot_create(&plots[0]));
  CHECK_OK(datamunge_plot_RPlot_create(&plots[1]));
  datamunge_plot_PlotBuilder left = datamunge_plot_RPlot_builder(plots[0]), right = datamunge_plot_RPlot_builder(plots[1]);
  datamunge_plot_GanMetric metric = {datamunge_text_of("FID"), steps, 2, scores, 1};
  CHECK_STATUS(datamunge_plot_gan_losses(&left, &right, d, 2, g, 2, 8, &metric), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_gan_losses: one metric value per step");
  metric.n_values = 2;
  CHECK_OK(datamunge_plot_gan_losses(&left, &right, d, 2, g, 2, 8, &metric));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plots[0], &view);
  CHECK_STR(view.subtitle.data, "last 2 steps: D 1.3, G 0.8; balanced game D 1.386, G 0.693");
  CHECK(view.n_series == 6);
  datamunge_plot_RPlot_view(plots[1], &view);
  CHECK_STR(view.subtitle.data, "12 → 10; lowest at step 2");
  CHECK(view.n_series == 2 && view.settings->x_min == 0 && view.settings->x_max == 2);
  datamunge_plot_RPlot_free(plots[0]);
  datamunge_plot_RPlot_free(plots[1]);

  const double a[] = {0, 1}, b[] = {1, 0}, c[] = {0, 0};
  const datamunge_plot_SheetImage first[] = {{1, 2, 1, a, 2, {0}}, {1, 2, 1, b, 2, {0}}};
  const datamunge_plot_SheetImage second[] = {{1, 2, 1, c, 2, {0}}, {1, 2, 1, c, 2, {0}}};
  datamunge_plot_EpochSamples epochs[] = {{first, 2, datamunge_text_of("early")}, {second, 2, datamunge_text_of("late")}};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_plot_samples_by_epoch(epochs, 2, 1, 2, datamunge_text_of("Samples"), &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  if (svg) {
    CHECK(strstr(svg, "SD 0.5") != NULL);
    CHECK(strstr(svg, "SD 0; change 0.5") != NULL);
  }
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  epochs[1].count = 1;
  CHECK_STATUS(datamunge_plot_samples_by_epoch(epochs, 2, 1, 2, (datamunge_text){0}, &diagram), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(diagram == NULL);
  CHECK_STR(datamunge_last_error(), "plot_samples_by_epoch: every row needs the same number of samples");
  return check_finish();
}
