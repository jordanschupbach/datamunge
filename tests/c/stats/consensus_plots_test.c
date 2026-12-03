/* C tests for stats/consensus_plots.h. */
#include <datamunge/stats/consensus_plots.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  /* Two blocks {0, 2} and {1, 3}. */
  const double c[16] = {1, 0.1, 0.9, 0.2, 0.1, 1, 0.0, 0.8, 0.9, 0.0, 1, 0.1, 0.2, 0.8, 0.1, 1};
  const datamunge_cmat_f64 m = datamunge_cmat_f64_of(c, 4, 4);
  size_t order[4];
  double *x = NULL, *y = NULL, a, pac, d[3];
  const double areas[3] = {0.5, 0.6, 0.62};
  size_t n = 0;
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;

  CHECK_OK(datamunge_stats_consensus_order(m, order));
  CHECK(order[0] == 0 && order[1] == 2 && order[2] == 1 && order[3] == 3);
  CHECK_STATUS(datamunge_stats_consensus_order(datamunge_cmat_f64_of(c, 2, 3), order), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "consensus_order: consensus must be nonempty and square");

  /* upper triangle: 0.1 0.9 0.2 0.0 0.8 0.1 */
  CHECK_OK(datamunge_stats_consensus_cdf(m, &x, &y, &n));
  CHECK(n == 5 && x[0] == 0.0 && x[1] == 0.1 && x[4] == 0.9);
  CHECK_NEAR(y[1], 0.5, 1e-15);
  CHECK(y[4] == 1);
  datamunge_free(x);
  datamunge_free(y);
  CHECK_OK(datamunge_stats_consensus_cdf_area(m, &a));
  CHECK_NEAR(a, 0.1 / 6 + 0.1 * 3 / 6 + 0.6 * 4 / 6 + 0.1 * 5 / 6, 1e-15);
  CHECK_OK(datamunge_stats_proportion_ambiguous(m, 0.1, 0.9, &pac));
  CHECK_NEAR(pac, 2.0 / 6.0, 1e-15);
  CHECK_STATUS(datamunge_stats_proportion_ambiguous(m, 0.9, 0.1, &pac), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "proportion_ambiguous: lower must be below upper");
  CHECK_STATUS(datamunge_stats_consensus_cdf(datamunge_cmat_f64_of(c, 1, 1), &x, &y, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "consensus_cdf: no finite off-diagonal value");
  CHECK_OK(datamunge_stats_consensus_delta_area(areas, 3, d));
  CHECK(d[0] == 0.5);
  CHECK_NEAR(d[1], 0.2, 1e-15);
  CHECK_NEAR(d[2], 0.02 / 0.6, 1e-15);
  CHECK_STATUS(datamunge_stats_consensus_delta_area(areas, 0, d), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_stats_plot_consensus_matrix(&b, m, datamunge_text_of("CM"), NULL, 0));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "CM") && text_is(v.x_label, "observations, ordered"));
  CHECK(text_is(v.subtitle, "4 observations; 33.3% of pairs ambiguous (0.1\xe2\x80\x93" "0.9)"));
  CHECK(v.n_series > 16);
  datamunge_plot_RPlot_free(rp);

  {
    const size_t ks[2] = {2, 3};
    datamunge_cmat_f64 ms[2];
    ms[0] = m, ms[1] = m;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_stats_plot_consensus_cdf(&b, ks, 2, ms, 2));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.subtitle, "lowest PAC at K = 2 (0.333)"));
    CHECK(v.n_series == 2 && v.series[0].nx == 12 && text_is(v.series[1].label, "K = 3 (PAC 0.333)"));
    CHECK_STATUS(datamunge_stats_plot_consensus_cdf(&b, ks, 2, ms, 1), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_consensus_cdf: one consensus matrix per cluster count");
    datamunge_plot_RPlot_free(rp);

    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_stats_plot_consensus_delta_area(&b, ks, 2, ms, 2));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.subtitle, "\xce\x94 falls below 0.1 after K = 2"));
    CHECK(v.n_series == 4 && text_is(v.series[3].label, "K = 2") && v.n_x_tick_labels == 2);
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
