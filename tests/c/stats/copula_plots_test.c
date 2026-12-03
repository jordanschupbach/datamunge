/* Tests for copula_plots.h: copula fit panels and tail-dependence curves. */
#include <datamunge/stats/copula_plots.h>

#include <datamunge/plot/plot.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/polychoric.h>

#include "../check.h"

#include <math.h>
#include <string.h>

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static datamunge_plot_RPlot* plots[2];
static datamunge_plot_PlotBuilder b[2];
static datamunge_plot_PlotBuilder* ptrs[2];

static void fresh(void) {
  int i;
  for (i = 0; i < 2; ++i) {
    if (plots[i]) datamunge_plot_RPlot_free(plots[i]);
    CHECK_OK(datamunge_plot_RPlot_create(&plots[i]));
    b[i] = datamunge_plot_RPlot_builder(plots[i]);
    ptrs[i] = &b[i];
  }
}

int main(void) {
  double r[4] = {1, 0.6, 0.6, 1}, td[4] = {1, 0.25, 0.25, 1}, u[80], z, c, expected;
  datamunge_stats_CopulaPlotFit fits[2];
  datamunge_plot_PlotView v;
  datamunge_cmat_f64 um;
  size_t k, ablines = 0;
  CHECK_OK(datamunge_stats_simulate_copula(datamunge_cmat_f64_of(r, 2, 2), DATAMUNGE_STATS_COPULA_GAUSSIAN, 0, 40, 3, u));
  um = datamunge_cmat_f64_of(u, 40, 2);
  fits[0].family = DATAMUNGE_STATS_COPULA_GAUSSIAN, fits[0].df = INFINITY;
  fits[0].correlation = datamunge_cmat_f64_of(r, 2, 2), fits[0].tail_dependence = datamunge_cmat_f64_of(NULL, 0, 0);
  fits[1].family = DATAMUNGE_STATS_COPULA_STUDENT_T, fits[1].df = 4;
  fits[1].correlation = datamunge_cmat_f64_of(r, 2, 2), fits[1].tail_dependence = datamunge_cmat_f64_of(td, 2, 2);
  fresh();
  CHECK_OK(datamunge_stats_plot_copula_fit(ptrs, um, &fits[0], 0, 1, datamunge_text_of("U1"), datamunge_text_n("U\0b", 3)));
  datamunge_plot_RPlot_view(plots[0], &v);
  CHECK(text_is(v.title, "Pseudo-observations") && text_is(v.x_label, "U1"));
  CHECK(v.y_label.size == 3 && memcmp(v.y_label.data, "U\0b", 3) == 0);
  CHECK(v.series[0].nx == 40 && v.series[0].x[5] == u[10] && v.series[0].color.alpha == 0.55);
  datamunge_plot_RPlot_view(plots[1], &v);
  CHECK(text_is(v.subtitle, "contours: fitted Gaussian copula density, ρ = 0.60"));
  CHECK(text_is(v.x_label, "Normal score, U1") && v.y_label.size == 17);
  CHECK(v.n_series >= 6 && v.settings->x_max == 3.6);
  CHECK_OK(datamunge_random_normal_quantile(u[0], 0, 1, &z));
  CHECK(v.series[0].x[0] == z);
  fresh();
  CHECK_OK(datamunge_stats_plot_tail_dependence(ptrs, um, fits, 2, 0, 1, 500, 7));
  datamunge_plot_RPlot_view(plots[0], &v);
  CHECK(text_is(v.title, "Lower tail") && text_is(v.y_label, "χ(q)"));
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON && text_is(v.series[1].label, "data (95% band)"));
  /* Only q with q n >= 10 keep data points: q >= 0.25 for 40 rows. */
  CHECK(v.series[1].nx > 0 && v.series[1].x[0] * 40 >= 10);
  CHECK(text_is(v.series[2].label, "Gaussian copula") && text_is(v.series[3].label, "t copula (ν = 4.0)"));
  CHECK_OK(datamunge_random_normal_quantile(0.01, 0, 1, &z));
  CHECK_OK(datamunge_stats_bivariate_normal_cdf(z, z, 0.6, &c));
  expected = 2 - log(1 - 0.02 + c) / log(0.99);
  CHECK_NEAR(v.series[2].y[0], expected, 1e-12);
  for (k = 0; k < v.n_ablines; ++k) ablines += v.ablines[k].value == 0.25;
  CHECK(ablines == 1);
  datamunge_plot_RPlot_view(plots[1], &v);
  CHECK(text_is(v.title, "Upper tail") && v.settings->x_max == 0.5);
  fresh();
  CHECK_STATUS(datamunge_stats_plot_tail_dependence(ptrs, um, fits, 0, 0, 1, 500, 7), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_tail_dependence: need at least one fitted copula");
  CHECK_STATUS(datamunge_stats_plot_tail_dependence(ptrs, datamunge_cmat_f64_of(u, 10, 2), fits, 1, 0, 1, 500, 7),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_tail_dependence: need at least 20 rows");
  CHECK_STATUS(datamunge_stats_plot_copula_fit(ptrs, um, &fits[0], 1, 1, datamunge_text_of("a"), datamunge_text_of("b")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_copula_fit: need two distinct columns");
  u[7] = 1.0;
  CHECK_STATUS(datamunge_stats_plot_copula_fit(ptrs, um, &fits[0], 0, 1, datamunge_text_of("a"), datamunge_text_of("b")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_copula_fit: pseudo-observations must lie in (0, 1)");
  u[7] = 0.5;
  fits[0].correlation = datamunge_cmat_f64_of(td, 1, 1);
  CHECK_STATUS(datamunge_stats_plot_copula_fit(ptrs, um, &fits[0], 0, 1, datamunge_text_of("a"), datamunge_text_of("b")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_copula_fit: the fit's dimension differs from the data");
  datamunge_plot_RPlot_free(plots[0]);
  datamunge_plot_RPlot_free(plots[1]);
  return check_finish();
}
