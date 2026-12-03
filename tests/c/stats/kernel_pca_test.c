/** @file kernel_pca_test.c
 *  @brief C tests of datamunge/stats/kernel_pca.h: validation, linear-kernel agreement with
 *         PCA geometry, centering invariants, projection statuses and the plot. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/kernel_pca.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

int main(void) {
  datamunge_stats_KernelPCAOptions o = {2, datamunge_text_of("sigmoid"), 1.0, 3.0, 1.0};
  datamunge_stats_KernelPCAKernel kind;
  CHECK_STATUS(datamunge_stats_kernel_pca_check(2, &o, &kind), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KernelPCA: kernel must be linear, rbf or polynomial");
  o.kernel = datamunge_text_of("polynomial");
  o.degree = 2.5;
  CHECK_STATUS(datamunge_stats_kernel_pca_check(2, &o, &kind), DATAMUNGE_INVALID_ARGUMENT);
  o.degree = 2;
  CHECK_OK(datamunge_stats_kernel_pca_check(2, &o, &kind));
  CHECK(kind == DATAMUNGE_STATS_KERNEL_PCA_POLYNOMIAL);

  /* Linear kernel: eigenvalues are (n - 1) times the covariance eigenvalues. */
  const double x[6] = {1, 2, 3, 4, 5, 6}, y[6] = {2, 1, 4, 3, 6, 5};
  const double* values[2] = {x, y};
  o.kernel = datamunge_text_of("linear");
  datamunge_stats_KernelPCAResult r;
  CHECK_OK(datamunge_stats_kernel_pca_fit(values, NULL, 2, 6, &o, &r));
  CHECK(r.observations == 6 && r.n_components == 2 && r.rank == 2);
  /* Covariance [[3.5, 2.9], [2.9, 3.5]]: eigenvalues 6.4 and 0.6, times n - 1 = 5. */
  CHECK_NEAR(r.all_eigenvalues[0], 32.0, 1e-10);
  CHECK_NEAR(r.all_eigenvalues[1], 3.0, 1e-10);
  for (size_t i = 0; i < 6; ++i) {
    double row = 0;
    for (size_t j = 0; j < 6; ++j) row += r.centered[i * 6 + j];
    CHECK_NEAR(row, 0.0, 1e-12);
  }
  double diag[5];
  CHECK_OK(datamunge_stats_kernel_pca_diagnostics(r.all_eigenvalues, r.rank, r.eigenvalues, r.centered, r.dual,
                                                  r.embedding, 6, 2, diag));
  CHECK_NEAR(diag[0], 35.0, 1e-10);
  CHECK_NEAR(diag[1], 1.0, 1e-12);
  CHECK(diag[4] < 1e-12);
  double variance[6], share[6], cumulative[6], residual[6];
  datamunge_stats_kernel_pca_spectrum(r.all_eigenvalues, 6, r.rank, variance, share, cumulative, residual);
  CHECK_NEAR(variance[0], 6.4, 1e-12);
  CHECK_NEAR(cumulative[1], 1.0, 1e-15);
  CHECK(share[3] == 0.0);

  /* Projecting the training rows reproduces the embedding; nulls and NaN get statuses. */
  const datamunge_stats_KernelPCAModel model = {r.kernel, 1.0, 3.0, 1.0, 6, 2, 2, r.training, r.feature_mean,
                                                r.kernel_mean, r.kernel_grand_mean, r.dual};
  double scores[12], norm[6], projected[6];
  datamunge_stats_KernelPCARowStatus status[6];
  CHECK_OK(datamunge_stats_kernel_pca_project(&model, values, NULL, 6, scores, norm, projected, status));
  CHECK_NEAR(scores[2], r.embedding[2], 1e-10);
  CHECK_NEAR(scores[11], r.embedding[11], 1e-10);
  CHECK_NEAR(norm[0], projected[0], 1e-10);
  const double qx[2] = {1, NAN}, qy[2] = {1, 1};
  const uint8_t qv[2] = {0, 1};
  const double* q[2] = {qx, qy};
  const uint8_t* qm[2] = {NULL, qv};
  CHECK_OK(datamunge_stats_kernel_pca_project(&model, q, qm, 2, scores, norm, projected, status));
  CHECK(status[0] == DATAMUNGE_STATS_KERNEL_PCA_MISSING_PREDICTOR && status[1] == DATAMUNGE_STATS_KERNEL_PCA_NONFINITE_PREDICTOR);
  CHECK(isnan(scores[0]) && isnan(norm[1]));

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_kernel_pca_plot(&b, datamunge_cmat_f64_of(r.embedding, 6, 2), 1, 0, NULL, 0));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 1 && v.series[0].label.size == 12);
  CHECK(v.x_label.size == 4 && memcmp(v.x_label.data, "KPC2", 4) == 0);
  CHECK_STATUS(datamunge_stats_kernel_pca_plot(&b, datamunge_cmat_f64_of(r.embedding, 6, 2), 2, 0, NULL, 0),
               DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "KernelPCA::plot_embedding: component unavailable");
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_KernelPCAResult_free(&r);

  /* RBF kernel diagonal is one; too many components for the rank. */
  o.kernel = datamunge_text_of("rbf");
  o.gamma = 0.5;
  CHECK_OK(datamunge_stats_kernel_pca_fit(values, NULL, 2, 6, &o, &r));
  CHECK(r.kernel_matrix[0] == 1.0 && r.kernel_matrix[7] == 1.0);
  datamunge_stats_KernelPCAResult_free(&r);
  o.kernel = datamunge_text_of("linear");
  o.n_components = 3;
  CHECK_STATUS(datamunge_stats_kernel_pca_fit(values, NULL, 2, 6, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KernelPCA: requested components exceed numerical kernel rank");
  CHECK(r.kept_rows == NULL);
  const double bad[6] = {1, 2, INFINITY, 4, 5, 6};
  const double* vb[2] = {bad, y};
  o.n_components = 1;
  CHECK_STATUS(datamunge_stats_kernel_pca_fit(vb, NULL, 2, 6, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KernelPCA: retained predictors must be finite");
  return check_finish();
}
