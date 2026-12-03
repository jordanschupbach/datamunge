/* C tests for causal/synthetic_control_plots.h. */
#include <datamunge/causal/synthetic_control_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  double y[4] = {1, 2, 4, 5}, synth[4] = {1, 2, 3, 3}, gap[4] = {0, 0, 1, 2}, w[3] = {0.25, 0.0001, 0.75},
         pg0[4] = {0.1, -0.1, 0.5, 0.2}, pg2[4] = {0, 0.2, -3, 1};
  size_t included[2] = {0, 2}, bad_included[1] = {7};
  datamunge_causal_SyntheticControlFit placebo[3];
  datamunge_causal_SyntheticControlPlacebos r;
  datamunge_plot_RPlot* rp[4];
  datamunge_plot_PlotBuilder b[4];
  datamunge_plot_PlotView v;
  int i;
  memset(&r, 0, sizeof r);
  memset(placebo, 0, sizeof placebo);
  r.treated.weights = w, r.treated.donor_count = 3, r.treated.synthetic = synth, r.treated.gap = gap;
  r.treated.period_count = 4, r.treated.pre_rmspe = 0, r.treated.post_rmspe = 1.58, r.treated.rmspe_ratio = 10;
  placebo[0].gap = pg0, placebo[0].period_count = 4, placebo[0].rmspe_ratio = 2;
  placebo[2].gap = pg2, placebo[2].period_count = 4, placebo[2].rmspe_ratio = 12;
  r.placebos = placebo, r.placebo_count = 3, r.included = included, r.included_count = 2, r.p_value = 2.0 / 3;
  for (i = 0; i < 4; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&rp[i]));
    b[i] = datamunge_plot_RPlot_builder(rp[i]);
  }
  CHECK_OK(datamunge_causal_plot_synthetic_control(&b[0], &b[1], &b[2], &b[3], y, 4, 2, &r, NULL, 0, NULL, 0));
  datamunge_plot_RPlot_view(rp[0], &v);
  CHECK(text_is(v.title, "Treated and synthetic paths") && v.n_series == 2);
  CHECK(v.ablines[0].value == 2.5 && v.series[0].x[3] == 4);
  datamunge_plot_RPlot_view(rp[1], &v);
  CHECK(text_is(v.title, "Gap: treated − synthetic"));
  CHECK(text_is(v.subtitle, "RMSPE pre 0, post 1.58; mean post gap 1.5"));
  datamunge_plot_RPlot_view(rp[2], &v);
  CHECK(text_is(v.subtitle, "2 of 3 donors with weight ≥ 0.001"));
  /* heaviest donor (3) on top: tick labels bottom-up */
  CHECK(v.n_y_tick_labels == 2 && text_is(v.y_tick_labels[0], "donor 1") && text_is(v.y_tick_labels[1], "donor 3"));
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_SEGMENT && v.n_series == 1);
  CHECK_NEAR(v.settings->x_max, 0.75 * 1.1, 1e-15);
  datamunge_plot_RPlot_view(rp[3], &v);
  CHECK(text_is(v.subtitle, "1 of 2 placebos have RMSPE ratio ≥ treated; p = 0.667"));
  CHECK(v.n_series == 3 && v.series[2].stroke_width == 2.4);
  CHECK_NEAR(v.settings->y_min, -3 - 0.05 * 5, 1e-15);
  for (i = 0; i < 4; ++i) datamunge_plot_RPlot_free(rp[i]);

  for (i = 0; i < 4; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&rp[i]));
    b[i] = datamunge_plot_RPlot_builder(rp[i]);
  }
  {
    const datamunge_text names[3] = {{"a", 1}, {"b", 1}, {"c", 1}};
    const double periods[4] = {2000, 2001, 2002, 2003};
    CHECK_OK(datamunge_causal_plot_synthetic_control(&b[0], &b[1], &b[2], &b[3], y, 4, 4, &r, names, 3, periods, 4));
    datamunge_plot_RPlot_view(rp[2], &v);
    CHECK(text_is(v.y_tick_labels[1], "c"));
    datamunge_plot_RPlot_view(rp[1], &v);
    CHECK(text_is(v.subtitle, "RMSPE pre 0, post 1.58; mean post gap nan"));
    CHECK_STATUS(datamunge_causal_plot_synthetic_control(&b[0], &b[1], &b[2], &b[3], y, 3, 2, &r, NULL, 0, NULL, 0),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_synthetic_control: result does not match the data");
    CHECK_STATUS(datamunge_causal_plot_synthetic_control(&b[0], &b[1], &b[2], &b[3], y, 4, 2, &r, names, 2, NULL, 0),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_synthetic_control: one name per donor");
    CHECK_STATUS(datamunge_causal_plot_synthetic_control(&b[0], &b[1], &b[2], &b[3], y, 4, 2, &r, NULL, 0, periods, 3),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_synthetic_control: one period per row");
    r.included = bad_included, r.included_count = 1;
    CHECK_STATUS(datamunge_causal_plot_synthetic_control(&b[0], &b[1], &b[2], &b[3], y, 4, 2, &r, NULL, 0, NULL, 0),
                 DATAMUNGE_OUT_OF_RANGE);
    r.included = included, r.included_count = 2, placebo[2].period_count = 3;
    CHECK_STATUS(datamunge_causal_plot_synthetic_control(&b[0], &b[1], &b[2], &b[3], y, 4, 2, &r, NULL, 0, NULL, 0),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_synthetic_control: placebo does not match the data");
  }
  for (i = 0; i < 4; ++i) datamunge_plot_RPlot_free(rp[i]);
  return check_finish();
}
