/** @file filter_plots_test.c
 *  @brief Verifies filter figure geometry, statistics, and validation. */
#include <datamunge/filter/filter_plots.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static datamunge_cvec_f64 cv(const double* x, size_t n) {
  datamunge_cvec_f64 v;
  v.data = x, v.size = n, v.stride = 1;
  return v;
}

typedef struct Plots {
  datamunge_plot_RPlot* rp[3];
  datamunge_plot_PlotBuilder b[3];
} Plots;

static void plots_open(Plots* p) {
  int i;
  for (i = 0; i < 3; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&p->rp[i]));
    p->b[i] = datamunge_plot_RPlot_builder(p->rp[i]);
  }
}

static void plots_close(Plots* p) {
  int i;
  for (i = 0; i < 3; ++i) datamunge_plot_RPlot_free(p->rp[i]);
}

int main(void) {
  Plots P;
  datamunge_plot_PlotView v;
  {
    const datamunge_filter_FigureLayout expected[] = {
      {3,1450,460,483,420},{2,1200,460,600,420},{3,1450,470,483,430},{2,1300,480,650,440}
    };
    for (size_t i = 0; i < sizeof(expected)/sizeof(*expected); ++i) {
      datamunge_filter_FigureLayout layout = {0};
      CHECK_OK(datamunge_filter_figure_layout((datamunge_filter_FigureKind)i, true, &layout));
      CHECK(layout.panels == expected[i].panels && layout.width == expected[i].width &&
            layout.height == expected[i].height);
      CHECK(layout.panel_width == expected[i].panel_width && layout.panel_height == expected[i].panel_height);
      CHECK_OK(datamunge_filter_figure_layout((datamunge_filter_FigureKind)i, false, &layout));
      CHECK(layout.panel_height == layout.height);
    }
    CHECK_STATUS(datamunge_filter_figure_layout(DATAMUNGE_FILTER_FIGURE_INNOVATIONS, false, NULL), DATAMUNGE_INVALID_ARGUMENT);
    datamunge_filter_FigureLayout layout = {0};
    CHECK_STATUS(datamunge_filter_figure_layout((datamunge_filter_FigureKind)35, false, &layout), DATAMUNGE_INVALID_ARGUMENT);

    const datamunge_cvec_f64 excessive = cv(NULL, SIZE_MAX / 2 + 1);
    const datamunge_filter_Rows innovation = {&excessive, 1};
    const datamunge_filter_Rows covariance = {NULL, excessive.size};
    double result;
    CHECK_STATUS(datamunge_filter_normalized_innovation_squared(innovation, &covariance, 1, &result), DATAMUNGE_NO_MEMORY);
    CHECK_STATUS(datamunge_filter_plot_filter_comparison(NULL, NULL, NULL, SIZE_MAX / 4 + 1, NULL,
        SIZE_MAX / 4 + 1, 0), DATAMUNGE_NO_MEMORY);
  }

  /* filter_track: {{1, 2}, {{4, 0}, {0, 1}}} -> mean 1, sd 2. */
  {
    const double x[2] = {1, 2}, r0[2] = {4, 0}, r1[2] = {0, 1};
    const datamunge_cvec_f64 rows[2] = {cv(r0, 2), cv(r1, 2)};
    datamunge_filter_KalmanStateView s;
    double mean, sd, m2[2], cov[4];
    s.x = cv(x, 2), s.P.rows = rows, s.P.n = 2;
    CHECK_OK(datamunge_filter_filter_track(&s, 1, 0, &mean, &sd));
    CHECK(mean == 1 && sd == 2);
    CHECK_STATUS(datamunge_filter_filter_track(&s, 1, 2, &mean, &sd), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "filter_track: a state lacks the coordinate");
    CHECK_OK(datamunge_filter_state_ellipse(&s, 0, 1, m2, cov));
    CHECK(m2[0] == 1 && m2[1] == 2 && cov[0] == 4 && cov[1] == 0 && cov[3] == 1);
    CHECK_STATUS(datamunge_filter_state_ellipse(&s, 0, 2, m2, cov), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "state_ellipse: the state lacks a coordinate");
  }

  /* plot_filter_track({{"f", {0, 1}, {1, 1}}}, {.truth = {0, 4}}). */
  {
    const double mean[2] = {0, 1}, sd[2] = {1, 1}, truth[2] = {0, 4};
    datamunge_filter_FilterTrack t;
    datamunge_filter_FilterTrackOptions o = datamunge_filter_FilterTrackOptions_default();
    datamunge_plot_RPlot* rp;
    datamunge_plot_PlotBuilder b;
    t.name = datamunge_text_of("f"), t.mean = mean, t.n_mean = 2, t.sd = sd, t.n_sd = 2;
    o.truth = truth, o.n_truth = 2;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_filter_plot_filter_track(&b, &t, 1, &o));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.subtitle, "RMSE (share inside \xC2\xB1" "2 sd): f 2.121 (50%)"));
    CHECK(text_is(v.title, "Filter track") && text_is(v.y_label, "state"));
    o.band_z = -1;
    CHECK_STATUS(datamunge_filter_plot_filter_track(&b, &t, 1, &o), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_filter_track: band_z must be non-negative");
    CHECK_STATUS(datamunge_filter_plot_filter_track(&b, NULL, 0, &o), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_filter_track: no tracks");
    datamunge_plot_RPlot_free(rp);

    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    o.band_z = 2;
    t.name = datamunge_text_n("f\0x", 3);
    CHECK_OK(datamunge_filter_plot_filter_track(&b, &t, 1, &o));
    datamunge_plot_RPlot_view(rp, &v);
    const char subtitle[] = "RMSE (share inside \xC2\xB1" "2 sd): f\0x 2.121 (50%)";
    CHECK(v.subtitle.size == sizeof(subtitle)-1 && memcmp(v.subtitle.data, subtitle, sizeof(subtitle)-1) == 0);
    datamunge_plot_RPlot_free(rp);
  }

  /* kalman_innovations({{{0}, {{5}}}}, {{2}}, {{1}}, {{3}}) -> nu 2, S 8; NIS 0.5; gain 0.625. */
  {
    const double x0 = 0, p0 = 5, z0 = 2, h0 = 1, r0 = 3;
    const datamunge_cvec_f64 Prow = cv(&p0, 1), zrow = cv(&z0, 1), hrow = cv(&h0, 1), rrow = cv(&r0, 1);
    datamunge_filter_KalmanStateView s;
    datamunge_filter_Rows z = {&zrow, 1}, H = {&hrow, 1}, R = {&rrow, 1}, Pr = {&Prow, 1};
    double *nu = NULL, *S = NULL, *K = NULL, nis;
    size_t m = 0, rows = 0, cols = 0;
    s.x = cv(&x0, 1), s.P = Pr;
    CHECK_OK(datamunge_filter_kalman_innovations(&s, 1, z, H, R, &nu, &S, &m));
    CHECK(m == 1 && nu[0] == 2 && S[0] == 8);
    {
      const datamunge_cvec_f64 nurow = cv(nu, 1), srow = cv(S, 1);
      const datamunge_filter_Rows nus = {&nurow, 1}, Ss = {&srow, 1};
      CHECK_OK(datamunge_filter_normalized_innovation_squared(nus, &Ss, 1, &nis));
      CHECK(nis == 0.5);
    }
    datamunge_free(nu), datamunge_free(S);
    CHECK_OK(datamunge_filter_kalman_gain(Pr, H, R, &K, &rows, &cols));
    CHECK(rows == 1 && cols == 1 && K[0] == 0.625);
    datamunge_free(K);
    CHECK_STATUS(datamunge_filter_kalman_innovations(&s, 1, z, H, z, &nu, &S, &m), DATAMUNGE_OK);
    datamunge_free(nu), datamunge_free(S);
    {
      const datamunge_filter_Rows none = {NULL, 0};
      CHECK_STATUS(datamunge_filter_kalman_innovations(&s, 1, z, H, none, &nu, &S, &m), DATAMUNGE_INVALID_ARGUMENT);
      CHECK_STR(datamunge_last_error(), "filter plots: R does not match H");
      CHECK_STATUS(datamunge_filter_kalman_gain(z, none, R, &K, &rows, &cols), DATAMUNGE_INVALID_ARGUMENT);
      CHECK_STR(datamunge_last_error(), "kalman_gain: P does not match H");
    }
    {
      const double zero = 0;
      const datamunge_cvec_f64 zr = cv(&zero, 1);
      const datamunge_filter_Rows Z = {&zr, 1};
      CHECK_STATUS(datamunge_filter_kalman_gain(Z, H, Z, &K, &rows, &cols), DATAMUNGE_INVALID_ARGUMENT);
      CHECK_STR(datamunge_last_error(), "filter plots: singular innovation covariance");
    }
  }

  /* plot_innovations({{1}, {-1}, {0.5}, {-0.5}}, {{1}} x 4, 2): "4 of 4 inside ±2√S (100%)". */
  {
    const double nuv[4] = {1, -1, 0.5, -0.5}, one = 1;
    datamunge_cvec_f64 nurows[4], srow = cv(&one, 1);
    datamunge_filter_Rows S[4], nu = {nurows, 4};
    int k;
    for (k = 0; k < 4; ++k) nurows[k] = cv(&nuv[k], 1), S[k].rows = &srow, S[k].n = 1;
    plots_open(&P);
    CHECK_OK(datamunge_filter_plot_innovations(&P.b[0], &P.b[1], &P.b[2], nu, S, 4, 2));
    datamunge_plot_RPlot_view(P.rp[0], &v);
    CHECK(text_is(v.subtitle, "4 of 4 inside \xC2\xB1" "2\xE2\x88\x9AS (100%)"));
    datamunge_plot_RPlot_view(P.rp[2], &v);
    CHECK(text_is(v.y_label, "NIS (\xCF\x87\xC2\xB2 with 1 df)"));
    CHECK_STATUS(datamunge_filter_plot_innovations(&P.b[0], &P.b[1], &P.b[2], nu, S, 4, 0), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_innovations: max_lag must be positive");
    nu.n = 2;
    CHECK_STATUS(datamunge_filter_plot_innovations(&P.b[0], &P.b[1], &P.b[2], nu, S, 2, 2), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_innovations: need at least three steps");
    plots_close(&P);
  }

  /* plot_covariance_ellipses({{"a", {0, 0}, identity}}, {.level = 0.5}): "50% ellipses; area a 4.355". */
  {
    datamunge_filter_CovarianceEllipse e;
    datamunge_filter_CovarianceEllipseOptions o = datamunge_filter_CovarianceEllipseOptions_default();
    datamunge_plot_RPlot* rp;
    datamunge_plot_PlotBuilder b;
    e.name = datamunge_text_of("a"), e.mean[0] = e.mean[1] = 0;
    e.cov[0][0] = e.cov[1][1] = 1, e.cov[0][1] = e.cov[1][0] = 0;
    o.level = 0.5;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_filter_plot_covariance_ellipses(&b, &e, 1, &o));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.subtitle, "50% ellipses; area a 4.355"));
    e.cov[0][1] = e.cov[1][0] = 3;
    CHECK_STATUS(datamunge_filter_plot_covariance_ellipses(&b, &e, 1, &o), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_covariance_ellipses: covariance must be positive semi-definite");
    o.level = 1;
    CHECK_STATUS(datamunge_filter_plot_covariance_ellipses(&b, &e, 1, &o), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_covariance_ellipses: level must lie in (0, 1)");
    datamunge_plot_RPlot_free(rp);
  }

  /* plot_gain_traces({{{0.5}}, {{0.4}}}, {{{0}, {{1}}}, {{0}, {{0.8}}}}). */
  {
    const double g0 = 0.5, g1 = 0.4, zero = 0, p0 = 1, p1 = 0.8, neg = -1;
    const datamunge_cvec_f64 gr0 = cv(&g0, 1), gr1 = cv(&g1, 1), pr0 = cv(&p0, 1), pr1 = cv(&p1, 1), prn = cv(&neg, 1);
    const datamunge_filter_Rows gains[2] = {{&gr0, 1}, {&gr1, 1}};
    datamunge_filter_KalmanStateView f[2];
    f[0].x = cv(&zero, 1), f[0].P.rows = &pr0, f[0].P.n = 1;
    f[1].x = cv(&zero, 1), f[1].P.rows = &pr1, f[1].P.n = 1;
    plots_open(&P);
    CHECK_OK(datamunge_filter_plot_gain_traces(&P.b[0], &P.b[1], gains, 2, f, 2, NULL, 0, NULL, 0));
    datamunge_plot_RPlot_view(P.rp[0], &v);
    CHECK(text_is(v.subtitle, "final K[0][0] 0.4; within 1% of final from step 2"));
    CHECK(v.n_series == 1 && text_is(v.series[0].label, "K[0] (x0)"));
    datamunge_plot_RPlot_view(P.rp[1], &v);
    CHECK(text_is(v.subtitle, "final variance x0 0.8"));
    f[1].P.rows = &prn;
    CHECK_STATUS(datamunge_filter_plot_gain_traces(&P.b[0], &P.b[1], gains, 2, f, 2, NULL, 0, NULL, 0),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_gain_traces: variances must be positive");
    f[1].P.n = 0;
    CHECK_STATUS(datamunge_filter_plot_gain_traces(&P.b[0], &P.b[1], gains, 2, f, 2, NULL, 0, NULL, 0),
                 DATAMUNGE_OUT_OF_RANGE);
    CHECK_STATUS(datamunge_filter_plot_gain_traces(&P.b[0], &P.b[1], gains, 2, f, 1, NULL, 0, NULL, 0),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_gain_traces: one gain and state per step");
    plots_close(&P);
  }

  /* particle_step and plot_particle_filter({{{0, 1}, {0.5, 0.5}}, {{0, 2}, {0.9, 0.1}}}). */
  {
    const double a[2] = {1, 2}, b2[1] = {3}, v0[2] = {0, 1}, w0[2] = {0.5, 0.5}, v1[2] = {0, 2}, w1[2] = {0.9, 0.1},
                 bad[2] = {0.5, -1};
    const datamunge_cvec_f64 parts[2] = {cv(a, 2), cv(b2, 1)};
    double out[2];
    datamunge_filter_ParticleStep steps[2];
    datamunge_filter_ParticlePlotOptions o = datamunge_filter_ParticlePlotOptions_default();
    CHECK_OK(datamunge_filter_particle_step(parts, 2, 0, out));
    CHECK(out[0] == 1 && out[1] == 3);
    CHECK_STATUS(datamunge_filter_particle_step(parts, 2, 1, out), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "particle_step: missing coordinate");
    CHECK_STATUS(datamunge_filter_particle_step(parts, 0, 0, out), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "particle_step: no update yet");
    steps[0].values = v0, steps[0].n_values = 2, steps[0].weights = w0, steps[0].n_weights = 2;
    steps[1].values = v1, steps[1].n_values = 2, steps[1].weights = w1, steps[1].n_weights = 2;
    plots_open(&P);
    CHECK_OK(datamunge_filter_plot_particle_filter(&P.b[0], &P.b[1], &P.b[2], steps, 2, &o));
    datamunge_plot_RPlot_view(P.rp[1], &v);
    CHECK(text_is(v.subtitle, "ESS 1.22 to 2 of 2; below N/10 at no step"));
    datamunge_plot_RPlot_view(P.rp[0], &v);
    CHECK(text_is(v.subtitle, "2 of 2 particles drawn"));
    datamunge_plot_RPlot_view(P.rp[2], &v);
    CHECK(text_is(v.subtitle, "largest N\xC2\xB7w: step 1 1, step 2 1.8"));
    steps[1].weights = bad;
    CHECK_STATUS(datamunge_filter_plot_particle_filter(&P.b[0], &P.b[1], &P.b[2], steps, 2, &o), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_particle_filter: weights must be non-negative");
    plots_close(&P);
  }

  /* plot_filter_comparison({{"a", {{{1}, {{1}}}, {{2}, {{1}}}}}}, {1, 3}): "RMSE: a 0.707". */
  {
    const double x0 = 1, x1 = 2, one = 1, truth[2] = {1, 3};
    const datamunge_cvec_f64 prow = cv(&one, 1);
    datamunge_filter_KalmanStateView s[2];
    datamunge_filter_FilterRun run;
    s[0].x = cv(&x0, 1), s[0].P.rows = &prow, s[0].P.n = 1;
    s[1].x = cv(&x1, 1), s[1].P.rows = &prow, s[1].P.n = 1;
    run.name = datamunge_text_of("a"), run.states = s, run.n_states = 2;
    plots_open(&P);
    CHECK_OK(datamunge_filter_plot_filter_comparison(&P.b[0], &P.b[1], &run, 1, truth, 2, 0));
    datamunge_plot_RPlot_view(P.rp[0], &v);
    CHECK(text_is(v.subtitle, "RMSE: a 0.707"));
    CHECK_STATUS(datamunge_filter_plot_filter_comparison(&P.b[0], &P.b[1], &run, 1, truth, 2, 1),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_filter_comparison: missing coordinate");
    CHECK_STATUS(datamunge_filter_plot_filter_comparison(&P.b[0], &P.b[1], &run, 1, truth, 1, 0),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_filter_comparison: every run needs one state per step");
    plots_close(&P);
  }
  return check_finish();
}
