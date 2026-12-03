/* C tests for stats/network_meta_plots.h. */
#include <datamunge/stats/network_meta_plots.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  const size_t s1[2] = {0, 1}, s2[2] = {1, 0}, s3[3] = {0, 1, 2}, bad[1] = {3};
  datamunge_stats_NetworkStudy studies[3];
  const datamunge_text names[3] = {{"A", 1}, {"B", 1}, {"C", 1}};
  /* d = (0, 1, 3): estimate(i, j) = d_i - d_j */
  const double est[9] = {0, -1, -3, 1, 0, -2, 3, 2, 0};
  double lo[9], hi[9];
  const double ps[3] = {0.1, 0.5, 0.9}, cum[9] = {0.1, 0.5, 1, 0.3, 0.6, 1, 0.6, 0.9, 1}, sucra[3] = {0.3, 0.45, 0.75};
  size_t i;
  memset(studies, 0, sizeof studies);
  studies[0].treatments = s1, studies[0].treatments_size = 2;
  studies[1].treatments = s2, studies[1].treatments_size = 2;
  studies[2].treatments = s3, studies[2].treatments_size = 3;
  for (i = 0; i < 9; ++i) lo[i] = est[i] - 0.5, hi[i] = est[i] + 0.5;

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_network(&b, studies, 3, NULL, 0));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Treatment network"));
  CHECK(text_is(v.subtitle, "3 treatments, 3 studies, 3 direct comparisons"));
  /* 3 edges, 3 count labels, then a node and a name per treatment */
  CHECK(v.n_series == 3 + 3 + 6);
  CHECK_NEAR(v.series[0].stroke_width, 11.5, 0); /* (0, 1) in all three studies */
  CHECK(text_is(v.series[3].label, "3"));
  CHECK(text_is(v.series[7].label, "T1 (3)"));
  CHECK(text_is(v.series[11].label, "T3 (1)"));
  CHECK(v.settings->hide_axes && !v.settings->show_grid);
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(datamunge_stats_plot_network(&b, studies, 0, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_network: no studies");
  studies[0].treatments = bad, studies[0].treatments_size = 1;
  CHECK_STATUS(datamunge_stats_plot_network(&b, studies, 1, names, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_network: treatment index without a name");

  CHECK_OK(datamunge_stats_plot_league(&b, datamunge_cmat_f64_of(est, 3, 3), datamunge_cmat_f64_of(lo, 3, 3),
                                       datamunge_cmat_f64_of(hi, 3, 3), ps, 3, names, 3, false, true));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "League table"));
  CHECK(v.n_series == 3 * 2 + 6 * 3);
  /* best P-score first: C on the diagonal of the top-left cell */
  CHECK(text_is(v.series[1].label, "C"));
  CHECK(text_is(v.series[3].label, "2.00"));      /* C vs B */
  CHECK(text_is(v.series[4].label, "[1.50, 2.50]"));
  CHECK(v.series[3].color.r == 255);              /* white ink on a strong fill */
  CHECK(text_is(v.subtitle, "row vs column; blue favours row, red column; pale: CI includes 0"));
  CHECK_STATUS(datamunge_stats_plot_league(&b, datamunge_cmat_f64_of(est, 3, 3), datamunge_cmat_f64_of(lo, 2, 2),
                                           datamunge_cmat_f64_of(hi, 3, 3), ps, 3, NULL, 0, false, true),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_plot_league(&b, datamunge_cmat_f64_of(est, 3, 3), datamunge_cmat_f64_of(lo, 3, 3),
                                           datamunge_cmat_f64_of(hi, 3, 3), ps, 3, names, 2, false, true),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_league: one name per treatment");
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_network_ranking(&b, datamunge_cmat_f64_of(cum, 3, 3), sucra, 3, 1000, NULL, 0));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.subtitle, "probability of being among the best r; 1000 draws"));
  CHECK(v.n_series == 6);
  CHECK(text_is(v.series[0].label, "T3 (SUCRA 0.75)") && v.series[0].y[0] == 0.6);
  CHECK(text_is(v.series[4].label, "T1 (SUCRA 0.30)"));
  CHECK(v.n_x_tick_labels == 3 && text_is(v.x_tick_labels[2], "3"));
  CHECK_NEAR(v.settings->x_max, 3.2, 1e-15);
  datamunge_plot_RPlot_free(plot);
  return check_finish();
}
