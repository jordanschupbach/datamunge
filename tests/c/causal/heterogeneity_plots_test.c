/** @file heterogeneity_plots_test.c
 *  @brief Verifies stable ranks, aligned truth and forest group labels in native plots. */
#include <datamunge/causal/heterogeneity_plots.h>

#include "../check.h"
#include <string.h>

/** @brief Compares one chart label by its bytes and length. */
static bool equals(datamunge_text value, const char* expected) {
  const size_t n = strlen(expected);
  return value.size == n && memcmp(value.data, expected, n) == 0;
}

int main(void) {
  const double est[] = {2, -2, 2, 1}, low[] = {1, -3, 0, -1}, high[] = {3, -1, 4, 2};
  const double truth[] = {100, 200, 300, 400};
  const datamunge_causal_SubgroupEffect groups[] = {
      {{"first", 5}, 7, 1, .2, 0, 2}, {{"second", 6}, 9, 3, .3, 1, 5},
  };
  datamunge_plot_RPlot *left = NULL, *right = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&left));
  CHECK_OK(datamunge_plot_RPlot_create(&right));
  if (left && right) {
    datamunge_plot_PlotBuilder l = datamunge_plot_RPlot_builder(left), r = datamunge_plot_RPlot_builder(right);
    const datamunge_cvec_f64 e = datamunge_cvec_f64_of(est, 4), lo = datamunge_cvec_f64_of(low, 4);
    const datamunge_cvec_f64 hi = datamunge_cvec_f64_of(high, 4), t = datamunge_cvec_f64_of(truth, 4);
    CHECK_OK(datamunge_causal_plot_heterogeneous_effects(&l, &r, e, lo, hi, groups, 2, 1.25, t));
    datamunge_plot_PlotView view;
    datamunge_plot_RPlot_view(left, &view);
    CHECK(equals(view.subtitle, "interval above 0: 1 of 4; below 0: 1; dashed: ATE 1.25"));
    CHECK(view.n_series == 4);
    if (view.n_series == 4) {
      CHECK(view.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON);
      CHECK(view.series[1].kind == DATAMUNGE_PLOT_KIND_SEGMENT);
      CHECK(view.series[2].y[0] == 200 && view.series[2].y[1] == 400 &&
            view.series[2].y[2] == 100 && view.series[2].y[3] == 300);
      CHECK(view.series[3].y[0] == -2 && view.series[3].y[1] == 1 && view.series[3].y[2] == 2);
    }
    datamunge_plot_RPlot_view(right, &view);
    CHECK(view.n_y_tick_labels == 2);
    if (view.n_y_tick_labels == 2) {
      CHECK(equals(view.y_tick_labels[0], "second (n = 9)"));
      CHECK(equals(view.y_tick_labels[1], "first (n = 7)"));
    }
    CHECK_STATUS(datamunge_causal_plot_heterogeneous_effects(&l, NULL, e, lo, hi, NULL, 0, 0,
        datamunge_cvec_f64_of(truth, 3)), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_heterogeneous_effects: one true effect per unit");
  }
  datamunge_plot_RPlot_free(left);
  datamunge_plot_RPlot_free(right);

  left = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&left));
  if (left) {
    const double missing[] = {NAN, -2, 2, 1};
    datamunge_plot_PlotBuilder l = datamunge_plot_RPlot_builder(left);
    const datamunge_cvec_f64 e = datamunge_cvec_f64_of(missing, 4), lo = datamunge_cvec_f64_of(low, 4);
    const datamunge_cvec_f64 hi = datamunge_cvec_f64_of(high, 4), t = datamunge_cvec_f64_of(truth, 4);
    CHECK_OK(datamunge_causal_plot_heterogeneous_effects(&l, NULL, e, lo, hi, NULL, 0, 1.25, t));
    datamunge_plot_PlotView view;
    datamunge_plot_RPlot_view(left, &view);
    CHECK(view.n_series == 4);
    if (view.n_series == 4) {
      CHECK(view.series[2].y[3] == 100);
      CHECK(isnan(view.series[3].y[3]));
    }
  }
  datamunge_plot_RPlot_free(left);
  return check_finish();
}
