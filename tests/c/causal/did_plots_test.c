/* C tests for causal/did_plots.h. */
#include <datamunge/causal/did_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const datamunge_causal_AggregatedEffect es[3] = {
      {-2, 0.1, 0.1, -0.1, 0.3}, {-1, -0.05, 0.1, -0.25, 0.15}, {0, 1.0, 0.1, 0.8, 1.2}};
  const datamunge_causal_AggregatedEffect d = {0, 1.0, 0.1, 0.8, 1.2};
  const double truth[3] = {0, 0, 1};
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_causal_plot_event_study(&b, es, 3, &d, truth, 3));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "Event study"));
  CHECK(text_is(v.subtitle, "pre-adoption: 0 of 2 intervals exclude 0; mean post effect 1 [0.8, 1.2]"));
  /* pre segments + points, post segments + points, truth line */
  CHECK(v.n_series == 5);
  CHECK(text_is(v.series[1].label, "pre-adoption") && v.series[1].nx == 2);
  CHECK(text_is(v.series[3].label, "post-adoption") && v.series[3].nx == 1);
  CHECK(text_is(v.series[4].label, "true effect") && v.series[4].y[2] == 1);
  CHECK(v.n_ablines == 2 && v.ablines[1].vertical && v.ablines[1].value == -0.5);
  /* lo = -0.25, hi = 1.2 */
  CHECK(v.settings->has_y_limits);
  CHECK_NEAR(v.settings->y_min, -0.25 - 0.08 * 1.45, 1e-15);
  CHECK_NEAR(v.settings->y_max, 1.2 + 0.25 * 1.45, 1e-15);
  CHECK_STATUS(datamunge_causal_plot_event_study(&b, es, 0, &d, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_event_study: empty event study");
  CHECK_STATUS(datamunge_causal_plot_event_study(&b, es, 3, &d, truth, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_event_study: one true value per event time");
  datamunge_plot_RPlot_free(rp);

  {
    const double unit[6] = {0, 0, 1, 1, 2, 2}, period[6] = {1, 2, 1, 2, 2, 1}, cohort[6] = {2, 2, 0, 0, 0, 0},
                 y[6] = {1, 3, 1, 1.5, 2.5, 3}, bad[6] = {2, 2, 3, 3, 2, 2};
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_causal_plot_did_trends(&b, unit, 6, period, 6, cohort, 6, y, 6));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.subtitle, "dashed: counterfactual under parallel trends with never-treated units"));
    /* never treated: line + points; cohort 2: line + points + dashes */
    CHECK(v.n_series == 5);
    CHECK(text_is(v.series[0].label, "never treated"));
    CHECK(v.series[0].nx == 2 && v.series[0].y[0] == 2 && v.series[0].y[1] == 2); /* (1 + 3) / 2, (1.5 + 2.5) / 2 */
    CHECK(text_is(v.series[2].label, "adopt in 2"));
    CHECK(v.series[4].kind == DATAMUNGE_PLOT_KIND_SEGMENT && v.series[4].nx == 8);
    /* counterfactual from (1, 1) to (2, 1 + 2 - 2) */
    CHECK(v.series[4].x[0] == 1 && v.series[4].y[0] == 1);
    CHECK(v.n_ablines == 1 && v.ablines[0].value == 1.5 && v.ablines[0].color.alpha == 0.35);
    CHECK_STATUS(datamunge_causal_plot_did_trends(&b, unit, 6, period, 5, cohort, 6, y, 6), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_did_trends: all columns must have the same length");
    CHECK_STATUS(datamunge_causal_plot_did_trends(&b, unit, 6, period, 6, bad, 6, y, 6), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_did_trends: need never-treated units (cohort 0)");
    CHECK_STATUS(datamunge_causal_plot_did_trends(&b, NULL, 0, NULL, 0, NULL, 0, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
