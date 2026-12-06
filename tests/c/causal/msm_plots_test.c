/** @file msm_plots_test.c
 *  @brief Native MSM weights and dose panels, including layer data and bounds.
 */
#include "../check.h"
#include <datamunge/causal/msm_plots.h>

/** @brief Compares the length-aware plot text with a literal.
 *  @param text Borrowed plot text.
 *  @param literal Expected NUL-terminated text.
 *  @return Nonzero when the content matches. */
static int equals(datamunge_text text, const char* literal) {
  return text.size == strlen(literal) && !memcmp(text.data, literal, text.size);
}

int main(void) {
  const double w[] = {1.3, 1, .9, .8}, t[] = {1, 0, 1, 0};
  const double beta[] = {2, -1}, covariance[] = {.04, -.01, -.01, .01}, dose[] = {2, 0};
  datamunge_plot_RPlot *left = NULL, *right = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&left));
  CHECK_OK(datamunge_plot_RPlot_create(&right));
  if (left && right) {
    datamunge_plot_PlotBuilder lp = datamunge_plot_RPlot_builder(left), rp = datamunge_plot_RPlot_builder(right);
    const datamunge_cvec_f64 weights = datamunge_cvec_f64_of(w, 4), time = datamunge_cvec_f64_of(t, 4);
    const datamunge_cvec_f64 coefficient = datamunge_cvec_f64_of(beta, 2), cov = datamunge_cvec_f64_of(covariance, 4);
    const datamunge_cvec_f64 grid = datamunge_cvec_f64_of(dose, 2);
    CHECK_OK(datamunge_causal_plot_msm(&lp, &rp, weights, time, coefficient, cov, DATAMUNGE_CAUSAL_MSM_LINEAR, grid,
                                      datamunge_text_of("Dose"), .95));
    datamunge_plot_PlotView view;
    datamunge_plot_RPlot_view(left, &view);
    CHECK(equals(view.title, "Weights by interval"));
    CHECK(equals(view.subtitle, "means 0.9 to 1.1; largest weight 1.3"));
    CHECK(view.n_ablines == 1 && view.n_series == 6);
    if (view.n_series == 6) {
      const datamunge_plot_DataSeriesView mean = view.series[5];
      CHECK(mean.kind == DATAMUNGE_PLOT_KIND_SCATTER && mean.nx == 2);
      CHECK_NEAR(mean.y[0], log10(.9), 1e-14);
      CHECK_NEAR(mean.y[1], log10(1.1), 1e-14);
    }
    datamunge_plot_RPlot_view(right, &view);
    CHECK(equals(view.title, "Fitted dose-response"));
    CHECK(equals(view.x_label, "Dose"));
    CHECK(view.n_series == 2);
    if (view.n_series == 2) {
      CHECK(view.series[1].x[0] == 0 && view.series[1].x[1] == 2);
      CHECK(view.series[1].y[0] == 2 && view.series[1].y[1] == 0);
      CHECK(view.series[0].x[0] == 0 && view.series[0].x[3] == 0);
      CHECK(view.series[0].y[0] > 2 && view.series[0].y[3] < 2);
    }
    const double nan_times[] = {0, 0, 1, NAN};
    CHECK_STATUS(datamunge_causal_plot_msm(&lp, &rp, weights, datamunge_cvec_f64_of(nan_times, 4), coefficient, cov,
        DATAMUNGE_CAUSAL_MSM_LINEAR, grid, datamunge_text_of("Dose"), .95), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_msm: times must not be NaN");
  }
  datamunge_plot_RPlot_free(right);
  datamunge_plot_RPlot_free(left);
  return check_finish();
}
