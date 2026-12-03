/* C tests for stats/power_plots.h. */
#include <datamunge/stats/power_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

/* Power e * n / 100 capped at 1; *user counts calls, and a negative *user fails. */
static datamunge_status linear_power(double e, size_t n, double* out, void* user) {
  int* calls = (int*)user;
  if (*calls < 0) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "callback failed");
  ++*calls;
  *out = e * (double)n / 100 < 1 ? e * (double)n / 100 : 1;
  return DATAMUNGE_OK;
}

static datamunge_status bad_power(double e, size_t n, double* out, void* user) {
  (void)e, (void)n, (void)user;
  *out = 1.5;
  return DATAMUNGE_OK;
}

int main(void) {
  const double effects[3] = {0, 0.5, 1}, flat[2] = {1, 1};
  const size_t sizes[3] = {20, 100, 200}, same[2] = {5, 5};
  int calls = 0;
  datamunge_plot_RPlot *rc = NULL, *rm = NULL;
  datamunge_plot_PlotBuilder cb, mb;
  datamunge_plot_PlotView vc, vm;
  CHECK_OK(datamunge_plot_RPlot_create(&rc));
  CHECK_OK(datamunge_plot_RPlot_create(&rm));
  cb = datamunge_plot_RPlot_builder(rc);
  mb = datamunge_plot_RPlot_builder(rm);
  CHECK_OK(datamunge_stats_plot_power(&cb, &mb, linear_power, &calls, effects, 3, sizes, 3, 0.8,
                                      datamunge_text_of("Effect"), datamunge_text_of("n")));
  /* 3 curves of 120 points, then 61 sample sizes (180 / 60 = 3 apart) x 50 effects */
  CHECK(calls == 3 * 120 + 61 * 50);
  datamunge_plot_RPlot_view(rc, &vc);
  datamunge_plot_RPlot_view(rm, &vm);
  CHECK(text_is(vc.title, "Power curves"));
  CHECK(text_is(vc.subtitle, "red line: target power 0.8; labels where each curve reaches 0.95"));
  CHECK(text_is(vc.x_label, "Effect") && text_is(vc.y_label, "Power"));
  /* target segment, then a line and a label per curve */
  CHECK(vc.n_series == 7);
  CHECK(text_is(vc.series[2].label, "n = 20") && vc.series[2].kind == DATAMUNGE_PLOT_KIND_TEXT);
  CHECK(text_is(vc.series[6].label, "n = 200"));
  /* n = 200 reaches 0.95 at e >= 0.475: first grid point 57 / 119 */
  CHECK(vc.series[6].x[0] == 57.0 / 119 || fabs(vc.series[6].x[0] - 57.0 / 119) < 1e-15);
  /* palette: lightest skipped, darkest for the largest n */
  CHECK(vc.series[1].color.r == 147 && vc.series[5].color.r == 30);
  CHECK(vc.series[6].color.r == 0 && vc.series[6].color.g == 4 && vc.series[6].color.b == 135);
  CHECK(text_is(vm.title, "Power map") && text_is(vm.x_label, "n") && text_is(vm.y_label, "Effect"));
  CHECK(text_is(vm.subtitle, "contours at 0.5, 0.8 (red) and 0.95; yellow = high power"));
  CHECK(vm.n_series >= 1);

  calls = -1;
  CHECK_STATUS(datamunge_stats_plot_power(&cb, &mb, linear_power, &calls, effects, 3, sizes, 3, 0.8,
                                          datamunge_text_of(""), datamunge_text_of("")),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "callback failed");
  CHECK_STATUS(datamunge_stats_plot_power(&cb, &mb, bad_power, NULL, effects, 3, sizes, 3, 0.8,
                                          datamunge_text_of(""), datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_power: power must lie in [0, 1]");
  CHECK_STATUS(datamunge_stats_plot_power(&cb, &mb, bad_power, NULL, flat, 2, sizes, 3, 0.8, datamunge_text_of(""),
                                          datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_power: effects must be increasing with at least two values");
  CHECK_STATUS(datamunge_stats_plot_power(&cb, &mb, bad_power, NULL, effects, 3, same, 2, 0.8, datamunge_text_of(""),
                                          datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_power: sample sizes must be increasing with at least two values");
  CHECK_STATUS(datamunge_stats_plot_power(&cb, &mb, bad_power, NULL, effects, 3, sizes, 3, 1, datamunge_text_of(""),
                                          datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_power: target must lie in (0, 1)");
  datamunge_plot_RPlot_free(rc);
  datamunge_plot_RPlot_free(rm);
  return check_finish();
}
