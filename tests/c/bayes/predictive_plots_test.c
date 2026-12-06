/** @file predictive_plots_test.c
 *  @brief Native predictive check, interval and calibration figure coverage.
 */
#include <datamunge/bayes/predictive_plots.h>

#include "../check.h"

/** @brief Finds the largest value in one strided dataset. */
static double largest(datamunge_cvec_f64 values) {
  double out = datamunge_cvec_f64_get(values, 0);
  for (size_t i = 1; i < values.size; ++i) {
    const double value = datamunge_cvec_f64_get(values, i);
    if (value > out) out = value;
  }
  return out;
}

/** @brief Supplies maxima for observations and replicates in one call. */
static datamunge_status maximum(void* user, const datamunge_bayes_PredictiveData* data, double* observed, double* out) {
  size_t* calls = user;
  ++*calls;
  *observed = largest(data->observations);
  for (size_t i = 0; i < data->replicate_count; ++i) out[i] = largest(data->replicates[i]);
  return DATAMUNGE_OK;
}

int main(void) {
  const double observed[] = {1, 2, 9}, training[] = {1, 2, 3, 2, 1, 2, 0, 3, 4};
  const datamunge_cvec_f64 rows[] = {{training + 2, 3, -1}, {training + 3, 3, 1}, {training + 6, 3, 1}};
  const datamunge_bayes_PredictiveData data = {{observed, 3, 1}, rows, 3};
  datamunge_plot_RPlot *a = NULL, *b = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&a));
  CHECK_OK(datamunge_plot_RPlot_create(&b));
  if (!a || !b) goto done;
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(a), ecdf = datamunge_plot_RPlot_builder(b);
  datamunge_plot_PlotView view;
  CHECK_OK(datamunge_bayes_plot_ppc_density(&plot, &data, 2, false));
  datamunge_plot_RPlot_view(a, &view);
  CHECK(view.n_series == 3);
  CHECK_STR(view.subtitle.data, "2 of 3 replicated densities");
  CHECK_OK(datamunge_bayes_plot_ppc_density(&plot, &data, 0, true));
  datamunge_plot_RPlot_view(a, &view);
  CHECK_STR(view.subtitle.data, "bars: observed; points: replicated median, 90% interval (3)");
  const double too_wide[] = {1, INFINITY, 2};
  const datamunge_bayes_PredictiveData nonfinite = {{too_wide, 3, 1}, rows, 3};
  CHECK_STATUS(datamunge_bayes_plot_ppc_density(&plot, &nonfinite, 0, true), DATAMUNGE_INVALID_ARGUMENT);
  size_t calls = 0;
  CHECK_OK(datamunge_bayes_plot_ppc_statistic(&plot, &data, maximum, &calls, datamunge_text_of("max")));
  CHECK(calls == 1);
  datamunge_plot_RPlot_view(a, &view);
  CHECK_STR(view.subtitle.data, "observed 9; Pr(T(y_rep) ≥ T(y)) = 0.000 over 3 replicates");
  datamunge_cvec_f64 many[257];
  for (size_t i = 0; i < sizeof many / sizeof *many; ++i) many[i] = rows[i % 3];
  const datamunge_bayes_PredictiveData large = {{observed, 3, 1}, many, sizeof many / sizeof *many};
  CHECK_OK(datamunge_bayes_plot_ppc_statistic(&plot, &large, maximum, &calls, datamunge_text_of("max")));
  CHECK(calls == 2);
  datamunge_plot_RPlot_view(a, &view);
  CHECK_STR(view.subtitle.data, "observed 9; Pr(T(y_rep) ≥ T(y)) = 0.000 over 257 replicates");
  CHECK_OK(datamunge_bayes_plot_predictive_intervals(&plot, &data, datamunge_cvec_f64_of(NULL, 0),
                                                   datamunge_text_of("Observation")));
  datamunge_plot_RPlot_view(a, &view);
  CHECK_STR(view.subtitle.data, "1 of 3 observations outside their 90% interval (red)");
  const double pit[] = {.18, .39, .58, .84};
  CHECK_STATUS(datamunge_bayes_plot_loo_pit(&plot, &ecdf, datamunge_cvec_f64_of(pit, 4), 1, 4), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_bayes_plot_loo_pit(&plot, &ecdf, datamunge_cvec_f64_of(pit, 4), .05, 4));
  datamunge_plot_RPlot_view(b, &view);
  CHECK_STR(view.title.data, "LOO-PIT ECDF difference");
  CHECK_CONTAINS(view.subtitle.data, "95% band");
  const datamunge_bayes_PsisLooPoint base[] = {{0, 0, .2, 0}, {2, 0, .9, 0}};
  const datamunge_bayes_PsisLooPoint other[] = {{0, 0, .1, 0}, {1, 0, .8, 0}};
  const datamunge_bayes_LooPlotView models[] = {{base, 2, .7, 2, 1}, {other, 2, .7, 1, 1}};
  const datamunge_text names[] = {{"A", 1}, {"B", 1}};
  CHECK_OK(datamunge_bayes_plot_pareto_k(&plot, models, datamunge_cvec_f64_of(NULL, 0), datamunge_text_of("x")));
  datamunge_plot_RPlot_view(a, &view);
  CHECK_STR(view.subtitle.data, "1 of 2 above 0.7 (red); 0 above 1");
  CHECK_OK(datamunge_bayes_plot_model_comparison(&plot, models, names, 2));
  datamunge_plot_RPlot_view(a, &view);
  CHECK_STR(view.subtitle.data, "best: A");
  CHECK(view.n_y_tick_labels == 2);
  if (view.n_y_tick_labels == 2) CHECK_STR(view.y_tick_labels[0].data, "B");
  const size_t ranks[] = {0, 1, 2};
  CHECK_OK(datamunge_bayes_plot_sbc_parameter(&plot, &ecdf, datamunge_cvec_sz_of(ranks, 3), 2, 0, .002, .5,
                                            datamunge_text_of("θ"), .05));
  datamunge_plot_RPlot_view(a, &view);
  CHECK_STR(view.subtitle.data, "3 fits; χ² p = 0.002; mean scaled rank 0.500");
  datamunge_plot_RPlot_view(b, &view);
  CHECK_STR(view.title.data, "ECDF difference: θ");
done:
  datamunge_plot_RPlot_free(b);
  datamunge_plot_RPlot_free(a);
  return check_finish();
}
