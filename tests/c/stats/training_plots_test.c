/* C tests for stats/training_plots.h. */
#include <datamunge/stats/training_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const double train[4] = {1.0, 0.6, 0.4, 0.3}, val[4] = {1.1, 0.7, 0.65, 0.8}, acc[4] = {0.5, 0.7, 0.8, 0.75};
  const double nan_val[2] = {NAN, NAN}, epochs[4] = {10, 20, 30, 40};
  datamunge_stats_MetricHistory m[2];
  datamunge_stats_BestEpoch be;
  datamunge_plot_RPlot *r0 = NULL, *r1 = NULL;
  datamunge_plot_PlotBuilder b0, b1;
  datamunge_plot_PlotBuilder* panels[2];
  datamunge_plot_PlotView v;

  m[0].name = datamunge_text_of("NLL"), m[0].train = train, m[0].n_train = 4, m[0].validation = val;
  m[0].n_validation = 4, m[0].higher_is_better = false;
  m[1].name = datamunge_text_of("accuracy"), m[1].train = NULL, m[1].n_train = 0, m[1].validation = acc;
  m[1].n_validation = 4, m[1].higher_is_better = true;
  CHECK_OK(datamunge_stats_best_epoch(&m[0], NULL, 0, &be));
  CHECK(be.index == 2 && be.epoch == 3 && be.value == 0.65);
  CHECK_OK(datamunge_stats_best_epoch(&m[1], epochs, 4, &be));
  CHECK(be.index == 2 && be.epoch == 30 && be.value == 0.8);
  CHECK_STATUS(datamunge_stats_best_epoch(&m[1], epochs, 3, &be), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "training history: one epoch label per value");

  CHECK_OK(datamunge_plot_RPlot_create(&r0));
  CHECK_OK(datamunge_plot_RPlot_create(&r1));
  b0 = datamunge_plot_RPlot_builder(r0), b1 = datamunge_plot_RPlot_builder(r1);
  panels[0] = &b0, panels[1] = &b1;
  CHECK_OK(datamunge_stats_plot_training_history(panels, m, 2, NULL, 0, 0));
  datamunge_plot_RPlot_view(r0, &v);
  CHECK(text_is(v.subtitle, "selected epoch 3: train 0.4, validation 0.65; final validation 0.8"));
  CHECK(v.n_series == 4 && text_is(v.series[3].label, "selected epoch 3") && v.series[3].nx == 2);
  datamunge_plot_RPlot_view(r1, &v);
  CHECK(text_is(v.subtitle, "selected epoch 3: validation 0.8; best validation 0.8 at epoch 3"));
  CHECK(text_is(v.title, "accuracy") && text_is(v.y_label, "accuracy"));
  CHECK_STATUS(datamunge_stats_plot_training_history(panels, m, 2, NULL, 0, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_training_history: select_by out of range");
  m[1].validation = nan_val, m[1].n_validation = 2;
  CHECK_STATUS(datamunge_stats_plot_training_history(panels, m, 2, NULL, 0, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_training_history: series differ in length");
  CHECK_STATUS(datamunge_stats_best_epoch(&m[1], NULL, 0, &be), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "best_epoch: every validation value is NaN");
  datamunge_plot_RPlot_free(r1);
  datamunge_plot_RPlot_free(r0);

  {
    const double a[3] = {0.1, 0.1, 0.1}, c[3] = {0.2, 0.1, 0.0};
    datamunge_stats_NamedSchedule s[2];
    s[0].name = datamunge_text_of("constant"), s[0].rates = a, s[0].n_rates = 3;
    s[1].name = datamunge_text_of("linear"), s[1].rates = c, s[1].n_rates = 3;
    CHECK_OK(datamunge_plot_RPlot_create(&r0));
    b0 = datamunge_plot_RPlot_builder(r0);
    CHECK_OK(datamunge_stats_plot_lr_schedules(&b0, s, 2));
    datamunge_plot_RPlot_view(r0, &v);
    CHECK(text_is(v.subtitle, "summed rate over 3 updates: constant 0.3; linear 0.3"));
    CHECK(v.settings->y_max == 1.5 * 0.2);
    s[1].n_rates = 2;
    CHECK_STATUS(datamunge_stats_plot_lr_schedules(&b0, s, 2), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_lr_schedules: schedules differ in length");
    datamunge_plot_RPlot_free(r0);
  }
  {
    const double lr[5] = {1e-4, 1e-3, 1e-2, 1e-1, 1}, loss[5] = {2, 1.8, 1.0, 0.9, 5};
    double sm[5];
    datamunge_stats_LrRangeTest r;
    CHECK_OK(datamunge_stats_lr_range_test(lr, 5, loss, 5, 0, 0, sm, &r));
    /* beta 0: no smoothing; central slopes per decade -0.2, -0.5, -0.45: steepest at index 1 */
    CHECK(sm[2] == 1.0 && r.minimum == 3 && r.steepest == 1 && r.steepest_lr == 1e-3 && r.minimum_lr == 0.1);
    CHECK_STATUS(datamunge_stats_lr_range_test(lr, 2, loss, 2, 0.9, 0, sm, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "lr_range_test: need at least three paired points");
    CHECK_STATUS(datamunge_stats_lr_range_test(lr, 5, loss, 5, 1, 0, sm, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "lr_range_test: beta must be in [0, 1)");
    CHECK_OK(datamunge_plot_RPlot_create(&r0));
    b0 = datamunge_plot_RPlot_builder(r0);
    CHECK_OK(datamunge_stats_plot_lr_range_test(&b0, lr, 5, loss, 5, 0, 0));
    datamunge_plot_RPlot_view(r0, &v);
    /* cap = 2 + 1.5 (2 - 0.9) = 3.65: the last loss is clipped */
    CHECK(text_is(v.subtitle,
                  "steepest descent at lr 0.001; minimum smoothed loss 0.9 at lr 0.1; 1 losses above 3.65 drawn at the top"));
    CHECK(v.n_series == 4 && v.series[0].y[4] < 3.66 && v.n_x_tick_positions > 0);
    datamunge_plot_RPlot_free(r0);
  }
  return check_finish();
}
