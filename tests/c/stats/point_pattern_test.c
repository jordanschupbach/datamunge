/** @file point_pattern_test.c
 *  @brief C tests for planar point-pattern summaries and Poisson intensity regression. */
#include <datamunge/stats/point_pattern.h>

#include "../check.h"

static datamunge_status intercept(void* user, double x, double y, const double** values, size_t* size) {
  static const double one = 1;
  (void)user;
  (void)x;
  (void)y;
  *values = &one;
  *size = 1;
  return DATAMUNGE_OK;
}

int main(void) {
  const datamunge_stats_RectangleWindow w = {0, 1, 0, 1};
  CHECK_NEAR(datamunge_stats_RectangleWindow_area(&w), 1, 0);
  const double pts[] = {0.5, 0.5, 0.6, 0.5};
  datamunge_cmat_f64 p = datamunge_cmat_f64_of(pts, 2, 2);
  const double r[] = {0.05, 0.2};
  double k[2], l[2];
  /* Two points 0.1 apart, no correction: K(r) = |W| / (n (n - 1)) * pairs within r. */
  CHECK_OK(datamunge_stats_ripley_k(p, &w, r, 2, DATAMUNGE_STATS_EDGE_NONE, k));
  CHECK_NEAR(k[0], 0, 0);
  CHECK_NEAR(k[1], 1, 1e-15);
  CHECK_OK(datamunge_stats_besag_l(p, &w, r, 2, DATAMUNGE_STATS_EDGE_NONE, l));
  CHECK_NEAR(l[1], sqrt(1 / 3.141592653589793), 1e-15);
  /* Isotropic weight is 1 when the circle stays inside the window. */
  CHECK_OK(datamunge_stats_ripley_k(p, &w, r, 2, DATAMUNGE_STATS_EDGE_ISOTROPIC, k));
  CHECK_NEAR(k[1], 1, 1e-15);
  CHECK_OK(datamunge_stats_ripley_k(p, &w, r, 2, DATAMUNGE_STATS_EDGE_TRANSLATION, k));
  CHECK_NEAR(k[1], 1 / 0.9, 1e-12);

  double gfun[2];
  CHECK_OK(datamunge_stats_nearest_neighbour_g(p, &w, r, 2, gfun));
  CHECK_NEAR(gfun[0], 0, 0);
  CHECK_NEAR(gfun[1], 1, 0);
  double ffun[2];
  CHECK_OK(datamunge_stats_empty_space_f(p, &w, r, 2, 16, ffun));
  CHECK(ffun[0] >= 0 && ffun[0] <= ffun[1] && ffun[1] <= 1);
  datamunge_stats_PairCorrelationOptions po = datamunge_stats_PairCorrelationOptions_default();
  double pc[2];
  CHECK_OK(datamunge_stats_pair_correlation(p, &w, r, 2, &po, pc));
  CHECK(pc[0] >= 0);
  po.correction = DATAMUNGE_STATS_EDGE_BORDER;
  CHECK_STATUS(datamunge_stats_pair_correlation(p, &w, r, 2, &po, pc), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pair_correlation: the border correction is not supported");

  const double outside[] = {0.5, 0.5, 1.5, 0.5};
  CHECK_STATUS(datamunge_stats_ripley_k(datamunge_cmat_f64_of(outside, 2, 2), &w, r, 2, DATAMUNGE_STATS_EDGE_NONE, k),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "point pattern: all points must lie inside the window");

  datamunge_stats_QuadratureScheme q;
  CHECK_OK(datamunge_stats_berman_turner_quadrature(p, &w, 4, 4, &q));
  CHECK(q.rows == 2 + 16 + 4 && q.data_points == 2);
  double total = 0;
  for (size_t i = 0; i < q.rows; ++i) total += q.weights[i];
  CHECK_NEAR(total, 1, 1e-12);
  datamunge_stats_QuadratureScheme_clear(&q);

  /* Intercept-only Poisson model: the fitted intensity is n / |W|. */
  datamunge_stats_PoissonProcessOptions opt = datamunge_stats_PoissonProcessOptions_default();
  datamunge_stats_PoissonProcessFit fit;
  CHECK_OK(datamunge_stats_poisson_process_regression(p, &w, intercept, NULL, &opt, &fit));
  CHECK(fit.p == 1 && fit.converged);
  CHECK_NEAR(exp(fit.coefficients[0]), 2, 1e-8);
  CHECK_NEAR(fit.expected_count, 2, 1e-8);
  double lambda = 0;
  CHECK_OK(datamunge_stats_poisson_process_intensity(fit.coefficients, fit.p, intercept, NULL, 0.3, 0.3, &lambda));
  CHECK_NEAR(lambda, 2, 1e-8);
  CHECK_STATUS(datamunge_stats_poisson_process_intensity(fit.coefficients, 2, intercept, NULL, 0.3, 0.3, &lambda),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_PoissonProcessFit_clear(&fit);

  double sim[20];
  CHECK_OK(datamunge_stats_simulate_csr(10, &w, 7, datamunge_mat_f64_of(sim, 10, 2)));
  for (size_t i = 0; i < 20; ++i) CHECK(sim[i] >= 0 && sim[i] < 1);
  double obs[2], th[2], lo[2], hi[2];
  CHECK_OK(datamunge_stats_csr_envelope(datamunge_cmat_f64_of(sim, 10, 2), &w, r, 2, DATAMUNGE_STATS_POINT_SUMMARY_L,
                                        19, 3, DATAMUNGE_STATS_EDGE_ISOTROPIC, obs, th, lo, hi));
  CHECK_NEAR(th[1], 0.2, 0);
  CHECK(lo[1] <= hi[1]);

  const double gx[] = {0.5}, gy[] = {0.5, 0.9};
  double dens[2];
  datamunge_stats_KernelIntensityOptions ko = {NAN, 1};
  CHECK_OK(datamunge_stats_kernel_intensity(p, &w, gx, 1, gy, 2, &ko, dens));
  CHECK(dens[0] > dens[1] && dens[1] > 0);
  CHECK_STATUS(datamunge_stats_kernel_intensity(p, &w, gx, 0, gy, 2, &ko, dens), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
