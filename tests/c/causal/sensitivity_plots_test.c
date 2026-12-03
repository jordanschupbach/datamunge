/* C tests for causal/sensitivity_plots.h. */
#include <datamunge/causal/sensitivity_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_causal_RosenbaumBound b[3] = {{1, 0, 0, 0, 0, 0.01, 0.01}, {2, 0, 0, 0, 0, 0.03, 0.001},
                                          {3, 0, 0, 0, 0, 0.07, 0.0001}};
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder pb;
  datamunge_plot_PlotView v;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  pb = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_causal_plot_rosenbaum(&pb, b, 3, 0.05));
  datamunge_plot_RPlot_view(rp, &v);
  /* the upper bound crosses 0.05 halfway between Gamma 2 and 3 */
  CHECK(text_is(v.subtitle, "upper p-value reaches 0.05 at Γ ≈ 2.50"));
  CHECK(v.n_ablines == 2 && v.ablines[1].vertical && fabs(v.ablines[1].value - 2.5) < 1e-12);
  CHECK(v.n_series == 3 && v.series[0].nx == 6 && v.series[0].y[3] == 0.07 && v.series[0].y[2] == 0.0001);
  CHECK(text_is(v.series[1].label, "upper bound") && text_is(v.series[2].label, "lower bound"));
  CHECK(text_is(v.x_label, "Γ (allowed odds of differential assignment)"));
  CHECK(v.settings->y_max == 1.2);
  datamunge_plot_RPlot_free(rp);
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  pb = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_causal_plot_rosenbaum(&pb, b, 3, 0.1));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.subtitle, "upper p-value stays below 0.1 up to Γ = 3"));
  CHECK(v.n_ablines == 1);
  CHECK_STATUS(datamunge_causal_plot_rosenbaum(&pb, b, 1, 0.05), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_rosenbaum: need at least two bounds");
  CHECK_STATUS(datamunge_causal_plot_rosenbaum(&pb, b, 3, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_rosenbaum: alpha must lie in (0, 1)");
  b[2].gamma = 2;
  CHECK_STATUS(datamunge_causal_plot_rosenbaum(&pb, b, 3, 0.05), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_rosenbaum: gamma must increase");
  datamunge_plot_RPlot_free(rp);

  {
    const double be[2] = {1.5, 2}, bo[2] = {2.5, 1.2}, low[1] = {0.5};
    const datamunge_text names[2] = {{"age", 3}, {"bmi", 3}};
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    pb = datamunge_plot_RPlot_builder(rp);
    /* E-value of RR = 2: 2 + sqrt(2) */
    CHECK_OK(datamunge_causal_plot_evalue(&pb, 2, NAN, NAN, be, 2, bo, 2, names, 2));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.title, "E-value contours"));
    CHECK(text_is(v.subtitle, "E-value 3.41 for the estimate"));
    CHECK(text_is(v.series[0].label, "explains away RR = 2") && v.series[0].nx == 120);
    /* the curve starts where RR_UD reaches the top and ends at RR_EU = top */
    CHECK_NEAR(v.series[0].y[0], v.settings->x_max, 1e-9);
    CHECK_NEAR(v.series[0].x[119], v.settings->x_max, 1e-9);
    CHECK_NEAR(v.settings->x_max, (2 + sqrt(2.0)) * 2.6, 1e-12);
    CHECK(text_is(v.series[2].label, "E = 3.41"));
    CHECK(text_is(v.series[3].label, "benchmark") && v.series[3].nx == 2);
    CHECK(text_is(v.series[4].label, "age") && text_is(v.series[5].label, "bmi"));
    CHECK(v.n_ablines == 1 && v.ablines[0].slope == 1);
    datamunge_plot_RPlot_free(rp);
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    pb = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_causal_plot_evalue(&pb, 2, 1.5, 2.6, NULL, 0, NULL, 0, NULL, 0));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.series[1].label, "explains away limit 1.5"));
    CHECK(text_is(v.subtitle, "E-value 3.41 for the estimate, 2.37 for the limit"));
    CHECK_STATUS(datamunge_causal_plot_evalue(&pb, 1, NAN, NAN, NULL, 0, NULL, 0, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_evalue: a risk ratio of 1 needs no confounding");
    CHECK_STATUS(datamunge_causal_plot_evalue(&pb, 2, NAN, NAN, be, 2, bo, 1, names, 2), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_evalue: one exposure ratio, outcome ratio and name per benchmark");
    CHECK_STATUS(datamunge_causal_plot_evalue(&pb, 2, NAN, NAN, low, 1, bo, 1, names, 1), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_evalue: benchmark ratios must be at least 1");
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
