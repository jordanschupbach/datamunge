/* Tests for missing_data_plots.h: missingness pattern matrix and imputed-value densities. */
#include <datamunge/stats/missing_data_plots.h>

#include <datamunge/plot/plot.h>

#include "../check.h"

#include <math.h>
#include <string.h>

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static datamunge_plot_RPlot* fresh(datamunge_plot_PlotBuilder* b) {
  datamunge_plot_RPlot* p = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  *b = datamunge_plot_RPlot_builder(p);
  return p;
}

static void test_pattern(void) {
  /* 5 rows, 3 columns: 3 complete rows, 1 missing column 2, 1 missing columns 0 and 2. */
  const double d[15] = {1, 2, 3, 4, 5, 6, 7, 8, NAN, NAN, 1, NAN, 2, 3, 4};
  const datamunge_text names[3] = {{"a", 1}, {"b", 1}, {"c", 1}};
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_missing_pattern(&b, datamunge_cmat_f64_of(d, 5, 3), names, 3));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Missingness patterns"));
  CHECK(text_is(v.subtitle, "3 patterns; 3 of 5 rows complete; 20.0% of cells missing"));
  CHECK(v.n_series == 9);
  /* Columns by increasing missing count: b (0), a (1), c (2). */
  CHECK(v.n_x_tick_labels == 3 && text_is(v.x_tick_labels[0], "b (0)") && text_is(v.x_tick_labels[2], "c (2)"));
  /* Patterns from the top: complete (3 rows), then 1 missing, then 2 missing; labels bottom-up. */
  CHECK(v.n_y_tick_labels == 3 && text_is(v.y_tick_labels[2], "3 rows, 0 missing") &&
        text_is(v.y_tick_labels[0], "1 rows, 2 missing"));
  CHECK(v.settings->has_margins && v.settings->margin_left == 150);
  datamunge_plot_RPlot_free(p);
  p = fresh(&b);
  CHECK_STATUS(datamunge_stats_plot_missing_pattern(&b, datamunge_cmat_f64_of(d, 0, 3), NULL, 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_missing_pattern: empty data");
  CHECK_STATUS(datamunge_stats_plot_missing_pattern(&b, datamunge_cmat_f64_of(d, 5, 3), names, 2),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_missing_pattern: one name per column");
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 0);
  datamunge_plot_RPlot_free(p);
}

static void test_imputed(void) {
  const double d[12] = {1, 0, NAN, 1, 2, 2, NAN, 3, 4, 4, 5, 5};
  const double c1[12] = {1, 0, 0.5, 1, 2, 2, 2.5, 3, 4, 4, 5, 5};
  const double c2[12] = {1, 0, -1, 1, 2, 2, 3.5, 3, 4, 4, 5, 5};
  datamunge_cmat_f64 completed[2];
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p = fresh(&b);
  completed[0] = datamunge_cmat_f64_of(c1, 6, 2);
  completed[1] = datamunge_cmat_f64_of(c2, 6, 2);
  CHECK_OK(datamunge_stats_plot_imputed_distributions(&b, datamunge_cmat_f64_of(d, 6, 2), completed, 2, 0,
                                                      datamunge_text_of("")));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Observed and imputed column 1"));
  /* Observed mean (1 + 2 + 4 + 5) / 4 = 3; imputed mean (0.5 + 2.5 - 1 + 3.5) / 4 = 1.375. */
  CHECK(text_is(v.subtitle, "means: observed 3, imputed 1.38 (2 × 2); 2 below observed min"));
  CHECK(v.n_series == 5 && text_is(v.series[0].label, "imputed (one curve per dataset)") &&
        text_is(v.series[2].label, "observed"));
  CHECK(v.series[3].nx == 4 && v.series[4].nx == 2 && v.series[4].x[0] == 0.5);
  CHECK(text_is(v.x_label, "column 1") && v.settings->x_min < -1);
  datamunge_plot_RPlot_free(p);
  p = fresh(&b);
  CHECK_STATUS(datamunge_stats_plot_imputed_distributions(&b, datamunge_cmat_f64_of(d, 6, 2), completed, 2, 2,
                                                          datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_imputed_distributions: column out of range");
  CHECK_STATUS(datamunge_stats_plot_imputed_distributions(&b, datamunge_cmat_f64_of(d, 6, 2), completed, 2, 1,
                                                          datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_imputed_distributions: the column has no missing values");
  CHECK_STATUS(datamunge_stats_plot_imputed_distributions(&b, datamunge_cmat_f64_of(d, 6, 2), completed, 0, 0,
                                                          datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_imputed_distributions: no completed datasets");
  completed[1] = datamunge_cmat_f64_of(c2, 4, 2);
  CHECK_STATUS(datamunge_stats_plot_imputed_distributions(&b, datamunge_cmat_f64_of(d, 6, 2), completed, 2, 0,
                                                          datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_imputed_distributions: completed data of the wrong shape");
  datamunge_plot_RPlot_free(p);
}

int main(void) {
  test_pattern();
  test_imputed();
  return check_finish();
}
