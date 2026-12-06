/** @file balance_plots_test.c
 *  @brief Native balance, overlap and weight diagnostic panel tests. */
#include <datamunge/causal/balance_plots.h>

#include "../check.h"
#include <string.h>

/** @brief Compares a borrowed label to a NUL-terminated string. */
static bool equals(datamunge_text actual, const char* expected) {
  const size_t n = strlen(expected);
  return actual.size == n && memcmp(actual.data, expected, n) == 0;
}

/** @brief Checks absolute differences, variance filtering, connectors and order. */
static void check_balance(void) {
  const double before[] = {.4, -9, -.3, -9}, after[] = {.05, -.02};
  const double ratios[] = {2, NAN};
  const datamunge_causal_BalanceView samples[] = {
      {{before, 2, 2}, {ratios, 2, 1}}, {{after, 2, 1}, {NULL, 0, 1}},
  };
  const datamunge_text stages[] = {{"before", 6}, {"after", 5}};
  const datamunge_text names[] = {{"age", 3}, {"binary", 6}};
  datamunge_plot_RPlot *a = NULL, *b = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&a));
  CHECK_OK(datamunge_plot_RPlot_create(&b));
  if (a && b) {
    datamunge_plot_PlotBuilder pa = datamunge_plot_RPlot_builder(a), pb = datamunge_plot_RPlot_builder(b);
    CHECK_OK(datamunge_causal_plot_balance(&pa, &pb, samples, 2, stages, 2, names, 2, .1));
    datamunge_plot_PlotView view;
    datamunge_plot_RPlot_view(a, &view);
    CHECK(equals(view.subtitle, "largest |SMD|: before 0.400, after 0.050"));
    CHECK(view.n_series == 3 && view.n_y_tick_labels == 2);
    if (view.n_series == 3) {
      CHECK(view.series[0].x[0] == .4 && view.series[0].x[1] == .3);
      CHECK(view.series[1].kind == DATAMUNGE_PLOT_KIND_SEGMENT);
      CHECK(view.series[2].x[1] == .02);
    }
    if (view.n_y_tick_labels == 2) CHECK(equals(view.y_tick_labels[0], "binary"));
    datamunge_plot_RPlot_view(b, &view);
    CHECK(view.n_series == 1 && view.n_ablines == 3);
    if (view.n_series == 1) {
      CHECK(view.series[0].nx == 1);
      CHECK_NEAR(view.series[0].x[0], log10(2.0), 1e-15);
    }
    CHECK_STATUS(datamunge_causal_plot_balance(&pa, &pb, samples, 2, stages, 1, names, 2, .1),
        DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_balance: one name per balance summary");
  }
  datamunge_plot_RPlot_free(a);
  datamunge_plot_RPlot_free(b);
}

/** @brief Checks a weighted overlap trace and included endpoint bins. */
static void check_overlap(void) {
  const int treatment[] = {1, 1, 1, 0, 0, 0};
  const double propensity[] = {.2, .5, 1, 0, .4, .6};
  const double weights[] = {1, 1, 1, 1, 2, 3};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  const datamunge_cvec_f64 p = datamunge_cvec_f64_of(propensity, 6), w = datamunge_cvec_f64_of(weights, 6);
  CHECK_OK(datamunge_causal_plot_propensity_overlap(&builder, p, treatment, 6, w, 2));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(equals(view.subtitle, "outside the other group's range: 1 treated, 1 controls"));
  CHECK(view.n_series == 7);
  if (view.n_series == 7) {
    const datamunge_plot_DataSeriesView* line = &view.series[4];
    CHECK(equals(line->label, "weighted controls") && line->nx == 4);
    CHECK(line->x[0] == 0 && line->x[3] == 1 && line->y[0] == -1 && line->y[3] == -1);
  }
  CHECK_STATUS(datamunge_causal_plot_propensity_overlap(&builder, p, treatment, 6, w, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_propensity_overlap: need at least one bin");
  datamunge_plot_RPlot_free(plot);
}

/** @brief Checks positive-weight counts, Kish ESS and the strict truncation count. */
static void check_weights(void) {
  const int treatment[] = {1, 1, 1, 0, 0, 0};
  const double weights[] = {1, 1, 2, 1, 1, 0}, truncation[] = {1, 1.5, 2};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  const datamunge_cvec_f64 w = datamunge_cvec_f64_of(weights, 6), t = datamunge_cvec_f64_of(truncation, 3);
  CHECK_OK(datamunge_causal_plot_weights(&builder, w, treatment, 6, t));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(equals(view.subtitle, "ESS: treated 2.67 of 3, controls 2 of 2; 1 above 1; 1 above 1.5; 0 above 2"));
  CHECK(view.n_y_tick_labels == 2 && view.n_ablines == 3 && view.n_series == 2);
  if (view.n_series == 2) {
    CHECK(view.series[0].nx == 3 && view.series[1].nx == 2);
    CHECK_NEAR(view.series[0].x[2], log10(2.0), 1e-15);
  }
  const double bad[] = {-1, 1, 2, 1, 1, 0};
  CHECK_STATUS(datamunge_causal_plot_weights(&builder, datamunge_cvec_f64_of(bad, 6), treatment, 6, t),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_weights: weights must be finite and nonnegative");
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  check_balance();
  check_overlap();
  check_weights();
  return check_finish();
}
