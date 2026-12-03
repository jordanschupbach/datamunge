/** @file ica_test.c
 *  @brief C tests of datamunge/stats/ica.h: validation, recovery of benchmark sources, whitening
 *         and reconstruction invariants, the fixed-point step, matching and the plot. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/ica.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../check.h"

int main(void) {
  datamunge_stats_ICAOptions o = {2, datamunge_text_of("tanh"), 200, 1e-6, 42};
  CHECK_STATUS(datamunge_stats_ica_check(2, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ICA: contrast must be logcosh, exp or cube");
  o.contrast = datamunge_text_of("logcosh");
  o.tol = 1;
  CHECK_STATUS(datamunge_stats_ica_check(2, &o), DATAMUNGE_INVALID_ARGUMENT);
  o.tol = 1e-8;

  /* Benchmark mixtures of two uniform sources are recovered almost exactly. */
  enum { N = 400 };
  double* t = malloc(N * sizeof *t);
  double* s = malloc(3 * N * sizeof *s);
  double* x = malloc(3 * N * sizeof *x);
  size_t k = 0;
  CHECK_STATUS(datamunge_stats_ica_benchmark(1, 1, datamunge_text_of("uniform"), &k, t, s, x), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_stats_ica_benchmark(N, 7, datamunge_text_of("uniform"), &k, t, s, x));
  CHECK(k == 2 && t[5] == 5.0);
  CHECK_NEAR(x[3], s[3] + .8 * s[N + 3], 1e-15);
  const double* values[2] = {x, x + N};
  datamunge_stats_ICAResult r;
  CHECK_OK(datamunge_stats_ica_fit(values, NULL, 2, N, &o, &r));
  CHECK(r.observations == N && r.n_components == 2 && r.converged);
  CHECK(r.history_count == r.iterations[0] + r.iterations[1]);
  double diag[4];
  CHECK_OK(datamunge_stats_ica_diagnostics(datamunge_cmat_f64_of(r.whitened, N, 2), datamunge_cmat_f64_of(r.sources, N, 2),
                                           datamunge_cmat_f64_of(r.rotation, 2, 2), datamunge_cmat_f64_of(r.centered, N, 2),
                                           datamunge_cmat_f64_of(r.mixing, 2, 2), diag));
  CHECK(diag[0] < 1e-10 && diag[1] < 1e-10 && diag[2] < 1e-12 && diag[3] < 1e-10);
  double mean[2], variance[2];
  CHECK_OK(datamunge_stats_ica_source_moments(datamunge_cmat_f64_of(r.sources, N, 2), mean, variance));
  CHECK_NEAR(mean[0], 0.0, 1e-12);
  CHECK_NEAR(variance[1], 1.0, 1e-10);
  CHECK(r.kurtosis[0] < -1.0 && r.kurtosis[1] < -1.0); /* uniform: excess kurtosis near -1.2 */

  /* Matching: each true source correlates almost perfectly with a distinct component. */
  double* ref = malloc(N * 2 * sizeof *ref);
  for (size_t i = 0; i < N; ++i) {
    ref[i * 2] = s[i];
    ref[i * 2 + 1] = s[N + i];
  }
  size_t component[2];
  double correlation[2], offset[2], multiplier[2];
  CHECK_OK(datamunge_stats_ica_source_matches(datamunge_cmat_f64_of(ref, N, 2), datamunge_cmat_f64_of(r.sources, N, 2),
                                              component, correlation, offset, multiplier));
  CHECK(component[0] != component[1]);
  CHECK(fabs(correlation[0]) > 0.99 && fabs(correlation[1]) > 0.99);

  /* Transform reproduces the training sources; inverse_transform the data. */
  double* scores = malloc(N * 2 * sizeof *scores);
  double* back = malloc(N * 2 * sizeof *back);
  CHECK_OK(datamunge_stats_ica_transform(values, NULL, 2, N, r.mean, datamunge_cmat_f64_of(r.unmixing, 2, 2),
                                         datamunge_mat_f64_of(scores, N, 2)));
  CHECK_NEAR(scores[11], r.sources[11], 1e-10);
  CHECK_OK(datamunge_stats_ica_inverse_transform(datamunge_cmat_f64_of(scores, N, 2), r.mean,
                                                 datamunge_cmat_f64_of(r.mixing, 2, 2), datamunge_mat_f64_of(back, N, 2)));
  CHECK_NEAR(back[2 * 9 + 1], x[N + 9], 1e-10);
  CHECK_STATUS(datamunge_stats_ica_inverse_transform(datamunge_cmat_f64_of(scores, N, 1), r.mean,
                                                     datamunge_cmat_f64_of(r.mixing, 2, 2), datamunge_mat_f64_of(back, N, 1)),
               DATAMUNGE_INVALID_ARGUMENT);
  const uint8_t present[2] = {1, 0};
  const uint8_t* valid[2] = {present, NULL};
  CHECK_STATUS(datamunge_stats_ica_transform(values, valid, 2, 2, r.mean, datamunge_cmat_f64_of(r.unmixing, 2, 2),
                                             datamunge_mat_f64_of(scores, 2, 2)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ICA::transform: null feature");

  /* A fixed-point step at a converged direction stays put. */
  double raw[2], dir[2];
  datamunge_stats_ICAFixedPointStep step = {raw, dir, 0, 0};
  CHECK_OK(datamunge_stats_ica_fixed_point_step(datamunge_cmat_f64_of(r.whitened, N, 2), r.rotation, 2,
                                                datamunge_text_of("logcosh"), datamunge_cmat_f64_of(NULL, 0, 0), &step));
  CHECK(step.alignment_error < 1e-6 && step.update_norm > 0);
  const double bad_w[2] = {1, 1};
  CHECK_STATUS(datamunge_stats_ica_fixed_point_step(datamunge_cmat_f64_of(r.whitened, N, 2), bad_w, 2,
                                                    datamunge_text_of("logcosh"), datamunge_cmat_f64_of(NULL, 0, 0), &step),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ICA step: w must have unit norm");

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(plot);
  datamunge_text* labels = malloc(N * sizeof *labels);
  for (size_t i = 0; i < N; ++i) labels[i] = datamunge_text_of(i % 2 ? "odd" : "even");
  CHECK_OK(datamunge_stats_ica_plot_sources(&b, datamunge_cmat_f64_of(r.sources, N, 2), 0, 1, labels, N));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 2 && v.series[0].label.size == 4); /* "even" sorts first */
  CHECK_STATUS(datamunge_stats_ica_plot_sources(&b, datamunge_cmat_f64_of(r.sources, N, 2), 0, 1, labels, N - 1),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_ica_plot_sources(&b, datamunge_cmat_f64_of(r.sources, N, 2), 2, 1, labels, N),
               DATAMUNGE_OUT_OF_RANGE);
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_ICAResult_free(&r);

  /* Constant data and rank failures. */
  const double flat[3] = {2, 2, 2};
  const double* fv[1] = {flat};
  o.n_components = 1;
  CHECK_STATUS(datamunge_stats_ica_fit(fv, NULL, 1, 3, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ICA: no nonconstant features");
  CHECK(r.kept_rows == NULL);
  free(t);
  free(s);
  free(x);
  free(ref);
  free(scores);
  free(back);
  free(labels);
  return check_finish();
}
