/* C tests for stats/layer_monitor_plots.h. */
#include <datamunge/stats/layer_monitor_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const double steps[2] = {0, 1}, first[2] = {0.01, 0.001}, last[2] = {1, 0.5}, a[2] = {1e-3, 2e-3},
               b2[2] = {1e-2, 1e-4}, bad[2] = {1, -1};
  datamunge_stats_LayerTrace layers[2];
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;

  layers[0].name = datamunge_text_of("first"), layers[0].values = first, layers[0].n_values = 2;
  layers[1].name = datamunge_text_of("last"), layers[1].values = last, layers[1].n_values = 2;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_stats_plot_gradient_flow(&b, steps, 2, layers, 2, datamunge_text_of("G")));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "G"));
  CHECK(text_is(v.subtitle, "at step 1: largest last 0.5, smallest first 0.001 (ratio 500)"));
  CHECK(v.n_series == 2 && v.series[0].ny == 2);
  CHECK_NEAR(v.series[0].y[1], -3.0, 1e-15);
  CHECK(text_is(v.series[1].label, "last"));
  CHECK(v.n_y_tick_positions > 0 && v.settings->has_y_limits);
  datamunge_plot_RPlot_free(rp);

  layers[0].name = datamunge_text_of("a"), layers[0].values = a;
  layers[1].name = datamunge_text_of("b"), layers[1].values = b2;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_stats_plot_update_ratios(&b, steps, 2, layers, 2, 1e-3, datamunge_text_of("U")));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.subtitle, "at step 1: b 0.0001 to a 0.002; reference 0.001"));
  CHECK(v.n_series == 3 && text_is(v.series[2].label, "reference"));
  CHECK_NEAR(v.series[2].y[0], -3.0, 1e-15);

  CHECK_STATUS(datamunge_stats_plot_update_ratios(&b, steps, 2, layers, 0, 1e-3, datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_update_ratios: no layers");
  CHECK_STATUS(datamunge_stats_plot_gradient_flow(&b, steps, 1, layers, 2, datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_gradient_flow: one value per step");
  layers[1].values = bad;
  CHECK_STATUS(datamunge_stats_plot_gradient_flow(&b, steps, 2, layers, 2, datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_gradient_flow: values must be positive and finite");
  datamunge_plot_RPlot_free(rp);

  {
    const double vals[4] = {0, 1, 0, 2}, nan_vals[2] = {0, NAN};
    datamunge_cvec_f64 lists[1];
    datamunge_stats_LayerSnapshot snap;
    datamunge_text names[1];
    size_t units[1] = {2};
    datamunge_plot_PlotBuilder* panels[1];
    lists[0] = datamunge_cvec_f64_of(vals, 4);
    snap.label = datamunge_text_of("end"), snap.layers = lists, snap.n_layers = 1;
    names[0] = datamunge_text_of("h");
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    panels[0] = &b;
    CHECK_OK(datamunge_stats_plot_layer_histograms(panels, names, 1, &snap, 1, units, 1, 30, datamunge_text_of("value")));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.subtitle, "zero 50.0%; dead 1 of 2"));
    CHECK(text_is(v.title, "h") && text_is(v.x_label, "value") && text_is(v.y_label, "density"));
    CHECK(v.n_series == 1 && v.series[0].nx == 62 && text_is(v.series[0].label, "end"));
    /* Density integrates to 1: 2 zeros in the first bin of width 2/30. */
    CHECK_NEAR(v.series[0].y[1], 2.0 / (4.0 * (2.0 / 30.0)), 1e-12);
    CHECK_OK(datamunge_stats_plot_layer_histograms(panels, names, 1, &snap, 1, NULL, 0, 4, datamunge_text_of("value")));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.subtitle, "zero 50.0%"));
    CHECK_STATUS(datamunge_stats_plot_layer_histograms(panels, names, 1, &snap, 1, units, 1, 0, datamunge_text_of("")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_layer_histograms: bins must be positive");
    units[0] = 3;
    CHECK_STATUS(datamunge_stats_plot_layer_histograms(panels, names, 1, &snap, 1, units, 1, 5, datamunge_text_of("")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_layer_histograms: values are not samples \xc3\x97 units");
    lists[0] = datamunge_cvec_f64_of(nan_vals, 2);
    CHECK_STATUS(datamunge_stats_plot_layer_histograms(panels, names, 1, &snap, 1, NULL, 0, 5, datamunge_text_of("")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_layer_histograms: values must be finite");
    CHECK_STATUS(datamunge_stats_plot_layer_histograms(panels, names, 0, &snap, 1, NULL, 0, 5, datamunge_text_of("")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_layer_histograms: need layers and snapshots");
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
