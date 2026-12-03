/* C tests for stats/source_separation_plots.h. */
#include <datamunge/stats/source_separation_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  /* two sources over four samples; the recovery swaps them and flips the second */
  const double s[8] = {1, 0, 2, 1, 3, 1, 4, 0};
  const double r[8] = {0, -1, 1, -2, 1, -3, 0, -4};
  const double a[4] = {0.5, -2, 1, 0.25}, perm[4] = {0, 2, -3, 0}, zero[4] = {1, 0, 0, 0};
  const double t[4] = {0, 1, 2, 3};
  const datamunge_cmat_f64 S = datamunge_cmat_f64_of(s, 4, 2), R = datamunge_cmat_f64_of(r, 4, 2);
  double c[4], amari;
  datamunge_plot_RPlot *r0 = NULL, *r1 = NULL, *r2 = NULL;
  datamunge_plot_PlotBuilder b0, b1, b2;
  datamunge_plot_PlotBuilder* panels[3];
  datamunge_plot_PlotView v;

  CHECK_OK(datamunge_stats_separation_matrix(S, R, c));
  CHECK_NEAR(c[0], 0.0, 1e-15);
  CHECK_NEAR(c[1], -1.0, 1e-15);
  CHECK_NEAR(c[2], 1.0, 1e-15);
  CHECK_STATUS(datamunge_stats_separation_matrix(S, datamunge_cmat_f64_of(r, 3, 2), c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "separation_matrix: row counts differ");
  CHECK_OK(datamunge_stats_amari_index(datamunge_cmat_f64_of(perm, 2, 2), &amari));
  CHECK(amari == 0);
  CHECK_OK(datamunge_stats_amari_index(datamunge_cmat_f64_of(a, 2, 2), &amari));
  /* rows: 2.5/2 - 1 + 1.25/1 - 1; columns: 1.5/1 - 1 + 2.25/2 - 1 */
  CHECK_NEAR(amari, (0.25 + 0.25 + 0.5 + 0.125) / 4.0, 1e-15);
  CHECK_STATUS(datamunge_stats_amari_index(datamunge_cmat_f64_of(zero, 2, 2), &amari), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "amari_index: zero row");

  CHECK_OK(datamunge_plot_RPlot_create(&r0));
  b0 = datamunge_plot_RPlot_builder(r0);
  CHECK_OK(datamunge_stats_plot_mixing_matrix(&b0, datamunge_cmat_f64_of(a, 2, 2), NULL, 0, NULL, 0,
                                              datamunge_text_of("Mixing matrix")));
  datamunge_plot_RPlot_view(r0, &v);
  CHECK(text_is(v.subtitle, "2 signals from 2 sources; largest |entry| 2 (x1, s2)"));
  CHECK(text_is(v.title, "Mixing matrix"));
  CHECK_STATUS(datamunge_stats_plot_mixing_matrix(&b0, datamunge_cmat_f64_of(a, 0, 2), NULL, 0, NULL, 0,
                                                  datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_mixing_matrix: empty matrix");
  datamunge_plot_RPlot_free(r0);

  CHECK_OK(datamunge_plot_RPlot_create(&r0));
  b0 = datamunge_plot_RPlot_builder(r0);
  CHECK_OK(datamunge_stats_plot_separation_matrix(&b0, S, R, datamunge_text_of("Sep")));
  datamunge_plot_RPlot_view(r0, &v);
  CHECK(text_is(v.subtitle, "Amari index 0; matched |r| 1, 1"));
  datamunge_plot_RPlot_free(r0);

  CHECK_OK(datamunge_plot_RPlot_create(&r0));
  b0 = datamunge_plot_RPlot_builder(r0);
  CHECK_OK(datamunge_stats_plot_signal_stack(&b0, t, 4, S, NULL, 0, datamunge_text_of("Signals")));
  datamunge_plot_RPlot_view(r0, &v);
  /* range 3, step 3.75: the first signal (mean 2.5) sits at 3.75 */
  CHECK(v.n_series == 2 && v.series[0].y[0] == 1 - 2.5 + 3.75);
  CHECK(v.n_y_tick_labels == 2 && text_is(v.y_tick_labels[0], "2") && v.y_tick_positions[1] == 3.75);
  CHECK_STATUS(datamunge_stats_plot_signal_stack(&b0, t, 3, S, NULL, 0, datamunge_text_of("")), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_signal_stack: one time per row");
  datamunge_plot_RPlot_free(r0);

  CHECK_OK(datamunge_plot_RPlot_create(&r0));
  CHECK_OK(datamunge_plot_RPlot_create(&r1));
  CHECK_OK(datamunge_plot_RPlot_create(&r2));
  b0 = datamunge_plot_RPlot_builder(r0), b1 = datamunge_plot_RPlot_builder(r1), b2 = datamunge_plot_RPlot_builder(r2);
  panels[0] = &b0, panels[1] = &b1, panels[2] = &b2;
  CHECK_OK(datamunge_stats_plot_source_separation(panels, t, 4, S, S, R, 3));
  datamunge_plot_RPlot_view(r0, &v);
  CHECK(text_is(v.title, "True sources") && v.series[0].nx == 3);
  datamunge_plot_RPlot_view(r2, &v);
  CHECK(text_is(v.title, "Recovered, matched to sources"));
  CHECK(text_is(v.subtitle, "matched |r|: 1, 1"));
  CHECK(text_is(v.y_tick_labels[1], "comp. 2 \xe2\x86\x92 s1"));
  CHECK_OK(datamunge_stats_plot_source_separation(panels, t, 4, datamunge_cmat_f64_of(s, 0, 2), S, R, 200));
  datamunge_plot_RPlot_view(r1, &v);
  CHECK(text_is(v.subtitle, "standardised; no true sources to match"));
  CHECK_STATUS(datamunge_stats_plot_source_separation(panels, t, 3, S, S, R, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_source_separation: row counts differ");
  datamunge_plot_RPlot_free(r2);
  datamunge_plot_RPlot_free(r1);
  datamunge_plot_RPlot_free(r0);
  return check_finish();
}
