/* C tests for ode/ode_plots.h. */
#include <datamunge/ode/ode_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static double g_out[2];

/* x' = -x, y' = x - y: a stable node at the origin. */
static datamunge_status node(void* self, double t, const double* y, size_t n, const double** out, size_t* size) {
  (void)self, (void)t, (void)n;
  g_out[0] = -y[0], g_out[1] = y[0] - y[1];
  *out = g_out, *size = 2;
  return DATAMUNGE_OK;
}

static datamunge_status exact(void* user, double t, const double** out, size_t* n) {
  (void)user;
  g_out[0] = exp(-t);
  *out = g_out, *n = 1;
  return DATAMUNGE_OK;
}

static datamunge_status euler(void* user, double re, double im, double* out_re, double* out_im) {
  (void)user;
  return datamunge_ode_stability_function(DATAMUNGE_ODE_EULER, re, im, out_re, out_im);
}

int main(void) {
  datamunge_plot_RPlot *a = NULL, *b = NULL;
  datamunge_plot_PlotBuilder ba, bb;
  datamunge_plot_PlotView v;
  double q = 0, re = 0, im = 0;
  bool any = false;

  {
    const double h[3] = {1, 0.5, 0.25}, e[3] = {1, 0.25, 0.0625}, same[2] = {1, 1};
    CHECK_OK(datamunge_ode_observed_order(h, 3, e, 3, &q));
    CHECK_NEAR(q, 2, 1e-12);
    CHECK_STATUS(datamunge_ode_observed_order(same, 2, e, 2, &q), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "observed_order: step sizes must differ");
    CHECK_STATUS(datamunge_ode_observed_order(h, 3, e, 2, &q), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "observed_order: need at least two matching points");
  }
  CHECK_OK(datamunge_ode_stability_function(DATAMUNGE_ODE_EULER, -2, 0, &re, &im));
  CHECK(re == -1 && im == 0);
  CHECK_OK(datamunge_ode_stability_function(DATAMUNGE_ODE_MIDPOINT, 0, 1, &re, &im));
  CHECK(re == 0.5 && im == 1);
  CHECK_OK(datamunge_ode_stability_function(DATAMUNGE_ODE_RK4, -1, 0, &re, &im));
  CHECK_NEAR(re, 1 - 1 + 0.5 - 1.0 / 6 + 1.0 / 24, 1e-15);
  CHECK_STATUS(datamunge_ode_stability_function(DATAMUNGE_ODE_ADAMS_BASHFORTH, 0, 0, &re, &im),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "stability_function: only one-step methods have a stability function here");

  /* Solution panel with an exact solution: error |exp(-t) - y|. */
  {
    const double t[3] = {0, 1, 2}, y0[1] = {1}, y1[1] = {0.5}, y2[1] = {0.1};
    const datamunge_cvec_f64 ys[3] = {{y0, 1, 1}, {y1, 1, 1}, {y2, 1, 1}};
    CHECK_OK(datamunge_plot_RPlot_create(&a));
    ba = datamunge_plot_RPlot_builder(a);
    CHECK_OK(datamunge_ode_plot_ode_solution(&ba, t, 3, ys, 3, NULL, 0, exact, NULL, datamunge_text_of("Solution")));
    datamunge_plot_RPlot_view(a, &v);
    CHECK(text_is(v.subtitle, "3 samples; largest error 0.132 (y0 at t = 1)"));
    CHECK(v.n_series == 3 && text_is(v.series[1].label, "y0") && text_is(v.series[2].label, "exact"));
    CHECK(v.settings->width == 900 && v.settings->height == 480);
    CHECK_STATUS(datamunge_ode_plot_ode_solution(&ba, t, 1, ys, 1, NULL, 0, NULL, NULL, datamunge_text_of("S")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_ode_solution: need at least two samples");
    datamunge_plot_RPlot_free(a);
  }

  /* Phase portrait: both nullclines cross once, at the origin. */
  {
    const datamunge_ode_RHS rhs = {NULL, node};
    datamunge_ode_PhasePortraitOptions o = datamunge_ode_PhasePortraitOptions_default();
    CHECK_OK(datamunge_plot_RPlot_create(&a));
    ba = datamunge_plot_RPlot_builder(a);
    o.arrows = 4;
    CHECK_OK(datamunge_ode_plot_phase_portrait(&ba, &rhs, &o));
    datamunge_plot_RPlot_view(a, &v);
    CHECK(text_is(v.title, "Phase portrait"));
    CHECK(strstr(v.subtitle.data, "nullclines cross in 1 place") != NULL);
    CHECK(v.settings->y_max == 4.5);
    o.arrows = 1;
    CHECK_STATUS(datamunge_ode_plot_phase_portrait(&ba, &rhs, &o), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_phase_portrait: need at least 2 arrows per side");
    datamunge_plot_RPlot_free(a);
  }

  /* Step history with one rejected RK45 trial. */
  {
    datamunge_ode_ODEAttempt at[3];
    memset(at, 0, sizeof at);
    at[0].kind = at[1].kind = at[2].kind = DATAMUNGE_ODE_ATTEMPT_RK45_TRIAL;
    at[0].step = 0.1, at[0].error_norm = 0.5, at[0].accepted = 1;
    at[1].step = 0.2, at[1].error_norm = 4, at[1].time_before = 0.1;
    at[2].step = 0.1, at[2].error_norm = 0.01, at[2].accepted = 1, at[2].time_before = 0.1;
    CHECK_OK(datamunge_plot_RPlot_create(&a));
    CHECK_OK(datamunge_plot_RPlot_create(&b));
    ba = datamunge_plot_RPlot_builder(a), bb = datamunge_plot_RPlot_builder(b);
    CHECK_OK(datamunge_ode_plot_step_history(&ba, &bb, at, 3, 0, 1, 21, &any));
    CHECK(any);
    datamunge_plot_RPlot_view(a, &v);
    CHECK(text_is(v.subtitle, "2 accepted, 1 rejected; steps 0.1 to 0.2; 21 callbacks"));
    datamunge_plot_RPlot_view(b, &v);
    CHECK(text_is(v.subtitle, "1 of 3 trials between 0.1 and 1"));
    CHECK_STATUS(datamunge_ode_plot_step_history(&ba, &bb, at, 0, 0, 1, 21, &any), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_step_history: the trace has no attempts");
    datamunge_plot_RPlot_free(a);
    datamunge_plot_RPlot_free(b);
  }

  /* Work-precision and convergence. */
  {
    const double w[3] = {100, 10, 1000}, e[3] = {1e-4, 1e-2, 1e-7}, h[3] = {0.1, 0.05, 0.025},
                 he[3] = {1e-2, 2.5e-3, 6.25e-4}, bad[1] = {-1};
    datamunge_ode_WorkPrecisionSeries ws[2] = {{{"a", 1}, w, 3, e, 3}, {{"b", 1}, w, 2, e, 2}};
    const datamunge_ode_ConvergenceSeries cs[1] = {{{"RK", 2}, h, 3, he, 3, 2.0}};
    CHECK_OK(datamunge_plot_RPlot_create(&a));
    ba = datamunge_plot_RPlot_builder(a);
    CHECK_OK(datamunge_ode_plot_work_precision(&ba, ws, 2, datamunge_text_of("WP")));
    datamunge_plot_RPlot_view(a, &v);
    CHECK(text_is(v.subtitle, "work to reach 1e-6: a 1000, b never"));
    CHECK(v.series[0].x[0] == 1 && v.series[0].x[2] == 3);
    ws[1].work = bad, ws[1].n_work = 1, ws[1].n_error = 1;
    CHECK_STATUS(datamunge_ode_plot_work_precision(&ba, ws, 2, datamunge_text_of("WP")), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_work_precision: values must be positive");
    datamunge_plot_RPlot_free(a);
    CHECK_OK(datamunge_plot_RPlot_create(&a));
    ba = datamunge_plot_RPlot_builder(a);
    CHECK_OK(datamunge_ode_plot_convergence_order(&ba, cs, 1, datamunge_text_of("C")));
    datamunge_plot_RPlot_view(a, &v);
    CHECK(text_is(v.subtitle, "fitted (expected) order: RK 2 (2)"));
    CHECK(text_is(v.series[0].label, "RK (order 2)"));
    datamunge_plot_RPlot_free(a);
  }

  /* Euler's region is the disc |1 + z| <= 1: stable on [-2, 0]. */
  {
    const datamunge_ode_StabilityFunction f[1] = {{{"Euler", 5}, euler, NULL}};
    const double rr[2] = {-3, 1}, ir[2] = {-2, 2};
    CHECK_OK(datamunge_plot_RPlot_create(&a));
    ba = datamunge_plot_RPlot_builder(a);
    CHECK_OK(datamunge_ode_plot_stability_regions(&ba, f, 1, rr, ir, 30, datamunge_text_of("Stab")));
    datamunge_plot_RPlot_view(a, &v);
    CHECK(text_is(v.subtitle, "stable on [\xE2\x88\x92" "a, 0] up to a = 2 Euler"));
    CHECK_STATUS(datamunge_ode_plot_stability_regions(&ba, f, 1, rr, ir, 19, datamunge_text_of("S")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_stability_regions: need at least 20 samples per side");
    datamunge_plot_RPlot_free(a);
  }
  return check_finish();
}
