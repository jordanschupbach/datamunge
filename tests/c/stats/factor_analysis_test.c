/** @file factor_analysis_test.c
 *  @brief C tests of datamunge/stats/factor_analysis.h: validation, a two-factor PAF fit,
 *         rotation invariants, oblique rotations, covariance helpers, sampling and plots. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/factor_analysis.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../check.h"

enum { P = 6, K = 2, N = 300 };

int main(void) {
  datamunge_stats_FactorAnalysisOptions o = {K, true, datamunge_text_of("quartimax"), 1000, 1e-8};
  CHECK_STATUS(datamunge_stats_factor_analysis_check(P, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "FactorAnalysis: rotation must be 'none' or 'varimax'");
  o.rotation = datamunge_text_of("varimax");
  CHECK_OK(datamunge_stats_factor_analysis_check(P, &o));

  /* Two-factor simple structure sampled from the model. */
  const double Lt[P * K] = {.8, 0, .7, 0, .9, 0, 0, .8, 0, .7, 0, .6};
  double u[P];
  for (size_t j = 0; j < P; ++j) u[j] = 1 - Lt[j * K] * Lt[j * K] - Lt[j * K + 1] * Lt[j * K + 1];
  double* x = malloc(P * N * sizeof *x);
  CHECK_OK(datamunge_stats_factor_model_sample(datamunge_cmat_f64_of(Lt, P, K), u, P, N, 11, x));
  u[0] = -1;
  CHECK_STATUS(datamunge_stats_factor_model_sample(datamunge_cmat_f64_of(Lt, P, K), u, P, N, 11, x),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "factor_model_sample: nonnegative uniqueness required");
  const double* values[P];
  for (size_t j = 0; j < P; ++j) values[j] = x + j * N;
  datamunge_stats_FactorAnalysisResult r;
  CHECK_OK(datamunge_stats_factor_analysis_fit(values, NULL, P, N, &o, &r));
  CHECK(r.observations == N && r.n_factors == K && r.converged && r.iterations > 0);
  CHECK(r.variance_explained[0] >= r.variance_explained[1]);
  CHECK_NEAR(r.total_variance, (double)P, 1e-12); /* correlation matrix */
  /* Each variable loads mainly on one factor; first three on a common one. */
  const size_t f0 = fabs(r.loadings[0]) > fabs(r.loadings[1]) ? 0 : 1;
  for (size_t j = 0; j < 3; ++j) CHECK(fabs(r.loadings[j * K + f0]) > 0.5 && fabs(r.loadings[j * K + 1 - f0]) < 0.25);
  for (size_t j = 0; j < P; ++j)
    CHECK_NEAR(r.communalities[j], r.loadings[j * K] * r.loadings[j * K] + r.loadings[j * K + 1] * r.loadings[j * K + 1], 1e-12);

  double common[P * P], fitted[P * P], residual[P * P], rms;
  CHECK_OK(datamunge_stats_factor_analysis_covariance(datamunge_cmat_f64_of(r.loadings, P, K), NULL,
                                                      datamunge_mat_f64_of(common, P, P)));
  CHECK_OK(datamunge_stats_factor_analysis_covariance(datamunge_cmat_f64_of(r.loadings, P, K), r.uniquenesses,
                                                      datamunge_mat_f64_of(fitted, P, P)));
  CHECK_NEAR(fitted[0], common[0] + r.uniquenesses[0], 1e-15);
  CHECK_OK(datamunge_stats_factor_analysis_residual(datamunge_cmat_f64_of(r.covariance, P, P),
                                                    datamunge_cmat_f64_of(fitted, P, P), datamunge_mat_f64_of(residual, P, P)));
  CHECK(residual[P] == 0.0 && fabs(residual[1]) < 0.1);
  CHECK_OK(datamunge_stats_covariance_residual_rms(datamunge_cmat_f64_of(r.covariance, P, P),
                                                   datamunge_cmat_f64_of(common, P, P), &rms));
  CHECK(rms < 0.1);
  double diag[6];
  CHECK_OK(datamunge_stats_factor_analysis_diagnostics(datamunge_cmat_f64_of(r.covariance, P, P),
                                                       datamunge_cmat_f64_of(r.loadings, P, K), r.communalities, diag));
  CHECK(diag[0] == 4.0 && diag[1] == 0.0); /* ((6-2)^2 - 6 - 2) / 2 */
  CHECK_NEAR(diag[2], rms, 0.0);

  /* Varimax preserves communalities; oblimin/promax give unit-diagonal factor correlations. */
  double rotated[P * K], pattern[P * K], structure[P * K], phi[K * K];
  bool converged = false;
  CHECK_OK(datamunge_stats_varimax_rotation(datamunge_cmat_f64_of(Lt, P, K), 100, 1e-10,
                                            datamunge_mat_f64_of(rotated, P, K)));
  CHECK_NEAR(rotated[0] * rotated[0] + rotated[1] * rotated[1], .64, 1e-12);
  CHECK_OK(datamunge_stats_oblimin(datamunge_cmat_f64_of(r.loadings, P, K), 0.0, 500, 1e-8, pattern, structure, phi,
                                   &converged));
  CHECK(converged && phi[0] == 1.0 && phi[3] == 1.0 && phi[1] == phi[2] && fabs(phi[1]) < 1);
  CHECK_OK(datamunge_stats_promax(datamunge_cmat_f64_of(r.loadings, P, K), 4.0, 500, 1e-8, pattern, structure, phi,
                                  &converged));
  CHECK(phi[0] == 1.0 && fabs(phi[1]) < 1);
  CHECK_STATUS(datamunge_stats_promax(datamunge_cmat_f64_of(r.loadings, P, K), 1.0, 500, 1e-8, pattern, structure, phi,
                                      &converged),
               DATAMUNGE_INVALID_ARGUMENT);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(plot);
  const datamunge_text names[P] = {datamunge_text_of("a"), datamunge_text_of("b"), datamunge_text_of("c"),
                                   datamunge_text_of("d"), datamunge_text_of("e"), datamunge_text_of("f")};
  CHECK_OK(datamunge_stats_factor_analysis_plot_loadings(&b, datamunge_cmat_f64_of(r.loadings, P, K), 0, 1, names, true));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series >= 2 && v.series[0].nx == 101);
  CHECK_STATUS(datamunge_stats_factor_analysis_plot_loadings(&b, datamunge_cmat_f64_of(r.loadings, P, K), 1, 1, names, true),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_FactorAnalysisResult_free(&r);

  const double flat[3] = {1, 1, 1};
  const double* fv[2] = {flat, x};
  o.n_factors = 1;
  CHECK_STATUS(datamunge_stats_factor_analysis_fit(fv, NULL, 2, 3, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "FactorAnalysis: each selected feature needs positive sample variance");
  CHECK(r.kept_rows == NULL);
  free(x);
  return check_finish();
}
