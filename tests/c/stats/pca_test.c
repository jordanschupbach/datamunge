/** @file pca_test.c
 *  @brief C tests of datamunge/stats/pca.h: closed-form one- and two-feature fits, projection,
 *         reconstruction, diagnostics and plots. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/pca.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

int main(void) {
  /* One feature {-1, 0, 1}, unscaled: variance 1, loading +-1. */
  const double x1[3] = {-1, 0, 1};
  const double* v1[1] = {x1};
  datamunge_stats_PCAOptions o = {true, false};
  datamunge_stats_PCAResult r;
  CHECK_OK(datamunge_stats_pca_fit(v1, NULL, 1, 3, &o, &r));
  CHECK(r.observations == 3 && r.features == 1 && r.rank == 1);
  CHECK(r.explained_variance[0] == 1.0 && fabs(r.loadings[0]) == 1.0 && r.means[0] == 0.0 && r.scales[0] == 1.0);
  double tail[1];
  CHECK_OK(datamunge_stats_pca_tail_sse(r.explained_variance, 1, 3, tail));
  CHECK(tail[0] == 0.0);
  datamunge_stats_PCAResult_free(&r);

  /* Two perfectly correlated features (y = 2x) with a null row, scaled: correlation PCA. */
  const double x[5] = {1, 2, 3, 4, 5}, y[5] = {2, 4, 6, 99, 10};
  const uint8_t vy[5] = {1, 1, 1, 0, 1};
  const double* v2[2] = {x, y};
  const uint8_t* m2[2] = {NULL, vy};
  o.scale = true;
  CHECK_OK(datamunge_stats_pca_fit(v2, m2, 2, 5, &o, &r));
  CHECK(r.observations == 4 && r.kept_rows[3] == 4);
  CHECK_NEAR(r.covariance[1], 1.0, 1e-15);
  CHECK_NEAR(r.explained_variance[0], 2.0, 1e-14);
  CHECK(r.explained_variance[1] >= 0.0 && r.explained_variance[1] < 1e-14);
  CHECK(r.rank == 1);
  double ratio[2], cum[2];
  datamunge_stats_pca_variance_ratio(r.explained_variance, 2, ratio);
  datamunge_stats_pca_cumulative_variance_ratio(r.explained_variance, 2, cum);
  CHECK_NEAR(ratio[0], 1.0, 1e-14);
  CHECK_NEAR(cum[1], 1.0, 1e-14);

  /* Full reconstruction returns the query; zero components return the means. */
  const double qx[2] = {0.5, 7}, qy[2] = {1, 14};
  const double* q[2] = {qx, qy};
  double z[4], t[4], back[4];
  CHECK_OK(datamunge_stats_pca_preprocess(q, NULL, 2, 2, r.means, r.scales, z));
  CHECK_OK(datamunge_stats_pca_project(datamunge_cmat_f64_of(z, 2, 2), datamunge_cmat_f64_of(r.loadings, 2, 2),
                                       datamunge_mat_f64_of(t, 2, 2)));
  CHECK_OK(datamunge_stats_pca_reconstruct(datamunge_cmat_f64_of(t, 2, 2), datamunge_cmat_f64_of(r.loadings, 2, 2),
                                           r.means, r.scales, 2, datamunge_mat_f64_of(back, 2, 2)));
  CHECK_NEAR(back[2], 7.0, 1e-12);
  CHECK_NEAR(back[3], 14.0, 1e-12);
  CHECK_OK(datamunge_stats_pca_reconstruct(datamunge_cmat_f64_of(t, 2, 2), datamunge_cmat_f64_of(r.loadings, 2, 2),
                                           r.means, r.scales, 0, datamunge_mat_f64_of(back, 2, 2)));
  CHECK(back[0] == r.means[0] && back[1] == r.means[1]);
  CHECK_STATUS(datamunge_stats_pca_reconstruct(datamunge_cmat_f64_of(t, 2, 2), datamunge_cmat_f64_of(r.loadings, 2, 2),
                                               r.means, r.scales, 3, datamunge_mat_f64_of(back, 2, 2)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PCA: invalid component prefix");
  double sse[3], rmse[3], orig[3];
  CHECK_OK(datamunge_stats_pca_reconstruction_curve(datamunge_cmat_f64_of(z, 2, 2),
                                                    datamunge_cmat_f64_of(r.loadings, 2, 2), r.scales, sse, rmse, orig));
  CHECK(sse[0] >= sse[1] && sse[1] >= sse[2] && sse[2] < 1e-20);
  CHECK_STATUS(datamunge_stats_pca_reconstruction_curve(datamunge_cmat_f64_of(z, 0, 2),
                                                        datamunge_cmat_f64_of(r.loadings, 2, 2), r.scales, sse, rmse,
                                                        orig),
               DATAMUNGE_INVALID_ARGUMENT);
  const uint8_t qnull[2] = {1, 0};
  const uint8_t* qm[2] = {qnull, NULL};
  CHECK_STATUS(datamunge_stats_pca_preprocess(q, qm, 2, 2, r.means, r.scales, z), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PCA: null query feature");

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_pca_plot_scores(&b, datamunge_cmat_f64_of(r.scores, 4, 2), r.explained_variance, 0, 1, NULL, 0));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 1 && v.series[0].nx == 4);
  CHECK(v.x_label.size == 12 && memcmp(v.x_label.data, "PC1 (100.0%)", 12) == 0);
  CHECK_STATUS(datamunge_stats_pca_plot_scores(&b, datamunge_cmat_f64_of(r.scores, 4, 2), r.explained_variance, 2, 1,
                                               NULL, 0),
               DATAMUNGE_OUT_OF_RANGE);
  datamunge_plot_RPlot_free(plot);
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_pca_plot_scree(&b, r.explained_variance, 2));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 1 && v.series[0].kind == DATAMUNGE_PLOT_KIND_BAR && v.n_x_tick_labels == 2);
  CHECK_NEAR(v.series[0].y[0], 100.0, 1e-12);
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_PCAResult_free(&r);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_pca_fit(v2, m2, 0, 5, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PCA: nonempty features required");
  CHECK_STATUS(datamunge_stats_pca_fit(v2, m2, 2, 1, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PCA: fewer than two complete rows");
  const double bad[3] = {1, INFINITY, 2};
  const double* vb[1] = {bad};
  CHECK_STATUS(datamunge_stats_pca_fit(vb, NULL, 1, 3, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PCA: nonfinite or unrepresentable arithmetic");
  CHECK(r.kept_rows == NULL);
  return check_finish();
}
