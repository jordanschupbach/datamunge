/* C tests for stats/mixture_plots.h. */
#include <datamunge/stats/mixture_plots.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const datamunge_stats_GaussianComponent2D unit = {1, 0, 0, 1, 0, 1};
  datamunge_stats_GaussianComponent2D bad = unit;
  double *x = NULL, *y = NULL;
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  size_t i;

  /* Unit circle of radius sqrt(-2 log(1 - mass)). */
  CHECK_OK(datamunge_stats_gaussian_ellipse(&unit, 0.5, 4, &x, &y));
  CHECK_NEAR(x[0], sqrt(2 * log(2.0)), 1e-15);
  CHECK(x[4] == x[0] && y[4] == y[0]);
  for (i = 0; i < 5; ++i) CHECK_NEAR(x[i] * x[i] + y[i] * y[i], 2 * log(2.0), 1e-14);
  datamunge_free(x);
  datamunge_free(y);
  CHECK_STATUS(datamunge_stats_gaussian_ellipse(&unit, 1, 4, &x, &y), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gaussian_ellipse: mass must be in (0, 1)");
  CHECK_STATUS(datamunge_stats_gaussian_ellipse(&unit, 0.5, 2, &x, &y), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gaussian_ellipse: at least 3 segments");
  bad.cov_xy = 1;
  CHECK_STATUS(datamunge_stats_gaussian_ellipse(&bad, 0.5, 8, &x, &y), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gaussian_ellipse: covariance must be positive definite");

  {
    const double px[3] = {0, 1, 5}, py[3] = {0, 1, 5}, r[6] = {0.9, 0.1, 0.6, 0.4, 0.2, 0.8};
    const datamunge_stats_GaussianComponent2D comps[2] = {{0.6, 0.5, 0.5, 1, 0, 1}, {0.4, 5, 5, 1, 0.5, 1}};
    const datamunge_cmat_f64 m = datamunge_cmat_f64_of(r, 3, 2);
    double u[3];
    CHECK_OK(datamunge_stats_classification_uncertainty(m, u));
    CHECK_NEAR(u[0], 0.1, 1e-15);
    CHECK_NEAR(u[1], 0.4, 1e-15);
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_stats_plot_mixture_components(&b, px, 3, py, 3, comps, 2, m, datamunge_text_of("x1"),
                                                     datamunge_text_of("x2")));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.subtitle, "2 components; weights 0.6, 0.4"));
    /* per component: points, two ellipses, mean */
    CHECK(v.n_series == 8 && text_is(v.series[0].label, "component 1 (w = 0.6)") && v.series[0].nx == 2);
    CHECK(v.series[1].nx == 73 && v.series[1].stroke_width == 2.2);
    CHECK_STATUS(datamunge_stats_plot_mixture_components(&b, px, 3, py, 2, comps, 2, m, datamunge_text_of(""),
                                                         datamunge_text_of("")),
                 DATAMUNGE_INVALID_ARGUMENT);
    datamunge_plot_RPlot_free(rp);

    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_stats_plot_classification_uncertainty(&b, px, 3, py, 3, m, 0.15, datamunge_text_of("x1"),
                                                             datamunge_text_of("x2")));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.subtitle, "2 of 3 points with uncertainty above 0.15; largest 0.4"));
    CHECK(text_is(v.series[0].label, "uncertainty > 0.15"));
    CHECK_STATUS(datamunge_stats_plot_classification_uncertainty(&b, px, 3, py, 3, datamunge_cmat_f64_of(r, 6, 1), 0.1,
                                                                 datamunge_text_of(""), datamunge_text_of("")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_classification_uncertainty: need at least two components");
    datamunge_plot_RPlot_free(rp);
  }
  {
    datamunge_stats_ModelScore s[5];
    s[0].family = datamunge_text_of("Tied"), s[0].size = 2, s[0].score = 110;
    s[1].family = datamunge_text_of("Tied"), s[1].size = 1, s[1].score = 120;
    s[2].family = datamunge_text_of("Full"), s[2].size = 1, s[2].score = 105;
    s[3].family = datamunge_text_of("Full"), s[3].size = 3, s[3].score = NAN;
    s[4].family = datamunge_text_of("Full"), s[4].size = 2, s[4].score = 100;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_stats_plot_information_criterion(&b, s, 5, datamunge_text_of("BIC"), true,
                                                        datamunge_text_of("components")));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.title, "BIC by model") && text_is(v.y_label, "BIC (lower is better)"));
    CHECK(text_is(v.subtitle, "best: Full at 2 (BIC 100); next family Tied at 2, 10 higher"));
    CHECK(v.n_series == 5 && v.series[0].x[0] == 1 && v.series[0].x[1] == 2 && text_is(v.series[4].label, "best"));
    CHECK(v.n_x_tick_labels == 2 && text_is(v.x_tick_labels[1], "2"));
    CHECK_STATUS(datamunge_stats_plot_information_criterion(&b, s + 3, 1, datamunge_text_of("BIC"), true,
                                                            datamunge_text_of("")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_information_criterion: no finite score");
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
