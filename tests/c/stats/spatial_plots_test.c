/* C tests for stats/spatial_plots.h. */
#include <datamunge/stats/spatial_plots.h>

#include <fenv.h>
#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }
static int text_starts(datamunge_text t, const char* s) { return t.size >= strlen(s) && memcmp(t.data, s, strlen(s)) == 0; }

typedef struct Plots {
  datamunge_plot_RPlot* rp[4];
  datamunge_plot_PlotBuilder b[4];
} Plots;

static void plots_open(Plots* p) {
  int i;
  for (i = 0; i < 4; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&p->rp[i]));
    p->b[i] = datamunge_plot_RPlot_builder(p->rp[i]);
  }
}

static void plots_close(Plots* p) {
  int i;
  for (i = 0; i < 4; ++i) datamunge_plot_RPlot_free(p->rp[i]);
}

int main(void) {
  Plots P;
  datamunge_plot_PlotView v;

  /* Variogram with one exponential model. */
  {
    datamunge_stats_VariogramBin bins[3];
    datamunge_stats_VariogramModel m = datamunge_stats_VariogramModel_default(), two[2];
    int k;
    for (k = 0; k < 3; ++k) {
      bins[k].distance = k + 1, bins[k].gamma = 0.3 * (k + 1), bins[k].pairs = 50, bins[k].direction = NAN;
      bins[k].lower = k, bins[k].upper = k + 1;
    }
    m.kind = DATAMUNGE_STATS_VARIOGRAM_EXPONENTIAL, m.range = 2;
    plots_open(&P);
    CHECK_OK(datamunge_stats_plot_variogram(&P.b[0], bins, 3, &m, 1, true));
    datamunge_plot_RPlot_view(P.rp[0], &v);
    CHECK(text_is(v.title, "Variogram"));
    CHECK(text_is(v.subtitle, "exponential: nugget 0, partial sill 1, range 2; grey: sill; labels: pairs per bin"));
    CHECK(v.n_series > 1 && text_is(v.series[0].label, "empirical"));
    two[0] = two[1] = m;
    CHECK_STATUS(datamunge_stats_plot_variogram(&P.b[1], bins, 3, two, 2, false), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_variogram: give no model, one model, or one per direction");
    CHECK_STATUS(datamunge_stats_plot_variogram(&P.b[1], bins, 0, NULL, 0, false), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_variogram: no bins");
    bins[1].direction = bins[2].direction = 45, bins[0].direction = 0;
    CHECK_OK(datamunge_stats_plot_variogram(&P.b[2], bins, 3, two, 2, false));
    datamunge_plot_RPlot_view(P.rp[2], &v);
    CHECK(text_is(v.title, "Directional variograms") && text_is(v.subtitle, "lines: fitted model per direction"));
    CHECK(text_is(v.series[1].label, "azimuth 45\xC2\xB0"));
    plots_close(&P);
  }

  /* Moran scatterplot on a line with nearest-neighbour weights: I = 0.4. */
  {
    const double xy[8] = {0, 0, 1, 0, 2, 0, 3, 0}, vals[4] = {1, 2, 3, 4}, flat[4] = {2, 2, 2, 2};
    const double w[16] = {0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    const datamunge_cmat_f64 C = datamunge_cmat_f64_of(xy, 4, 2), W = datamunge_cmat_f64_of(w, 4, 4);
    plots_open(&P);
    CHECK_OK(datamunge_stats_plot_moran_scatter(&P.b[0], vals, 4, W, datamunge_text_of("Moran scatterplot")));
    datamunge_plot_RPlot_view(P.rp[0], &v);
    CHECK(text_is(v.title, "Moran scatterplot"));
    CHECK(text_is(v.subtitle, "slope = Moran's I = 0.400 (row-standardized weights)"));
    CHECK_STATUS(datamunge_stats_plot_moran_scatter(&P.b[1], flat, 4, W, datamunge_text_of("M")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_moran_scatter: values are constant");
    CHECK_STATUS(datamunge_stats_plot_moran_scatter(&P.b[1], vals, 3, W, datamunge_text_of("M")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_moran_scatter: weights must be n-by-n");
    /* Weights graph: mutual 0-1, one-way 2->1 and 3->2. */
    CHECK_OK(datamunge_stats_plot_weights_graph(&P.b[2], C, W, datamunge_text_of("G")));
    datamunge_plot_RPlot_view(P.rp[2], &v);
    CHECK(text_is(v.subtitle, "4 locations; 3 links (2 one-way); mean 1.00 neighbours; 0 isolated"));
    CHECK(text_is(v.x_label, "x") && text_is(v.y_label, "y"));
    CHECK_STATUS(datamunge_stats_plot_weights_graph(&P.b[3], datamunge_cmat_f64_of(xy, 2, 4), W, datamunge_text_of("G")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_weights_graph: need an n-by-2 coordinate matrix matching the values");
    plots_close(&P);
  }

  /* LISA, spatial values and residuals on a 3 x 3 rook lattice. */
  {
    double xy[18], w[81];
    const double vals[9] = {1, 1, 2, 1, 2, 3, 2, 3, 3}, res[9] = {1, 0.5, -1, 0.2, 0, -0.3, -1, 0.4, 0.8};
    datamunge_stats_LocalStatisticOptions o;
    int i, j;
    for (i = 0; i < 9; ++i) xy[2 * i] = i / 3, xy[2 * i + 1] = i % 3;
    for (i = 0; i < 9; ++i)
      for (j = 0; j < 9; ++j) w[i * 9 + j] = fabs(xy[2 * i] - xy[2 * j]) + fabs(xy[2 * i + 1] - xy[2 * j + 1]) == 1;
    o.conditional = true, o.alternative = DATAMUNGE_STATS_SPATIAL_TWO_SIDED, o.permutations = 0, o.seed = 1;
    plots_open(&P);
    const int rounding = fegetround();
    const int upward = rounding >= 0 && fesetround(FE_UPWARD) == 0;
    CHECK_OK(datamunge_stats_plot_lisa(&P.b[0], &P.b[1], datamunge_cmat_f64_of(xy, 9, 2), vals, 9,
                                       datamunge_cmat_f64_of(w, 9, 9), &o, 0.05, 1));
    if (upward) {
      CHECK(fegetround() == FE_UPWARD);
      CHECK(fesetround(rounding) == 0);
    }
    datamunge_plot_RPlot_view(P.rp[1], &v);
    CHECK(text_is(v.title, "LISA cluster map"));
    CHECK(text_is(v.subtitle, "local Moran p < 0.05 (normal), unadjusted"));
    CHECK(v.n_series == 9 + 5 && text_starts(v.series[9].label, "high-high (") &&
          text_is(v.series[13].label, "not significant"));
    datamunge_plot_RPlot_view(P.rp[0], &v);
    CHECK(text_is(v.title, "Moran scatterplot"));
    CHECK_STATUS(datamunge_stats_plot_lisa(&P.b[2], &P.b[3], datamunge_cmat_f64_of(xy, 9, 2), vals, 9,
                                           datamunge_cmat_f64_of(w, 9, 9), &o, 1.0, 1),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_lisa: alpha must lie in (0, 1)");
    plots_close(&P);

    plots_open(&P);
    CHECK_OK(datamunge_stats_plot_spatial_values(&P.b[0], datamunge_cmat_f64_of(xy, 9, 2), vals, 9,
                                                 datamunge_text_of("Values"), 1, false));
    datamunge_plot_RPlot_view(P.rp[0], &v);
    CHECK(text_is(v.title, "Values"));
    CHECK_STATUS(datamunge_stats_plot_spatial_values(&P.b[1], datamunge_cmat_f64_of(xy, 9, 2), vals, 9,
                                                     datamunge_text_of("V"), -1, false),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_spatial_values: negative cell size");
    CHECK_OK(datamunge_stats_plot_spatial_residuals(&P.b[2], &P.b[3], datamunge_cmat_f64_of(xy, 9, 2), res, 9,
                                                    datamunge_cmat_f64_of(w, 9, 9), 1, datamunge_text_of("Residuals")));
    datamunge_plot_RPlot_view(P.rp[2], &v);
    CHECK(text_is(v.title, "Residuals") && text_starts(v.subtitle, "Moran's I "));
    datamunge_plot_RPlot_view(P.rp[3], &v);
    CHECK(text_is(v.title, "Moran scatterplot of residuals"));
    plots_close(&P);
  }

  /* Kriging panels, point-pattern functions and intensity. */
  {
    const double xy[6] = {0, 0, 1, 0, 0, 1}, z[3] = {1, 2, 3}, g[3] = {0, 0.5, 1};
    double pred[9], var[9], pts[60];
    const datamunge_stats_RectangleWindow win = {0, 1, 0, 1};
    const datamunge_stats_KernelIntensityOptions ko = {NAN, 1};
    const double r[3] = {0.05, 0.1, 0.15};
    int i;
    for (i = 0; i < 9; ++i) pred[i] = 1 + 0.2 * i, var[i] = 0.1 * i;
    plots_open(&P);
    CHECK_OK(datamunge_stats_plot_kriging(&P.b[0], &P.b[1], datamunge_cmat_f64_of(xy, 3, 2), z, 3, g, 3, g, 3, pred, 9,
                                          var, 9));
    datamunge_plot_RPlot_view(P.rp[0], &v);
    CHECK(text_is(v.title, "Kriging prediction") && text_is(v.subtitle, "3 samples (dots)"));
    datamunge_plot_RPlot_view(P.rp[1], &v);
    CHECK(text_is(v.subtitle, "largest 0.894, far from the samples"));
    CHECK_STATUS(datamunge_stats_plot_kriging(&P.b[2], &P.b[3], datamunge_cmat_f64_of(xy, 3, 2), z, 3, g, 3, g, 3, pred,
                                              8, var, 9),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_kriging: the result must hold one prediction per grid point");
    plots_close(&P);

    CHECK_OK(datamunge_stats_simulate_csr(30, &win, 5, datamunge_mat_f64_of(pts, 30, 2)));
    plots_open(&P);
    CHECK_OK(datamunge_stats_plot_point_pattern_functions(&P.b[0], &P.b[1], &P.b[2], &P.b[3],
                                                          datamunge_cmat_f64_of(pts, 30, 2), &win, r, 3, 9, 1));
    datamunge_plot_RPlot_view(P.rp[0], &v);
    CHECK(text_is(v.title, "Ripley's K") && text_starts(v.subtitle, "grey: 9 CSR simulations; above at "));
    datamunge_plot_RPlot_view(P.rp[1], &v);
    CHECK(text_is(v.y_label, "L(r) \xE2\x88\x92 r") && text_starts(v.subtitle, "above envelope at "));
    datamunge_plot_RPlot_view(P.rp[3], &v);
    CHECK(text_is(v.title, "Empty-space F"));
    plots_close(&P);

    plots_open(&P);
    CHECK_OK(datamunge_stats_plot_intensity(&P.b[0], datamunge_cmat_f64_of(pts, 30, 2), &win, &ko, 20));
    datamunge_plot_RPlot_view(P.rp[0], &v);
    CHECK(text_is(v.title, "Kernel intensity"));
    CHECK(text_starts(v.subtitle, "Gaussian \xCF\x83 = 0.125, edge-corrected; integral "));
    CHECK_STATUS(datamunge_stats_plot_intensity(&P.b[1], datamunge_cmat_f64_of(pts, 30, 2), &win, &ko, 1),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_intensity: grid must be at least 2");
    plots_close(&P);
  }
  return check_finish();
}
