/** @file nonlinear_least_squares_test.c
 *  @brief C tests for nonlinear least squares. */
#include <datamunge/stats/nonlinear_least_squares.h>

#include "../check.h"

static datamunge_status constant(void* user, const double* b, size_t p, double* mean, size_t n) {
  (void)user;
  (void)p;
  for (size_t i = 0; i < n; ++i) mean[i] = b[0];
  return DATAMUNGE_OK;
}

static datamunge_status line(void* user, const double* b, size_t p, double* mean, size_t n) {
  (void)user;
  (void)p;
  for (size_t i = 0; i < n; ++i) mean[i] = b[0] + b[1] * (double)i;
  return DATAMUNGE_OK;
}

static datamunge_status line_jacobian(void* user, const double* b, size_t p, datamunge_mat_f64 j) {
  (void)user;
  (void)b;
  (void)p;
  for (size_t i = 0; i < j.rows; ++i) {
    j.data[(ptrdiff_t)i * j.row_stride] = 1;
    j.data[(ptrdiff_t)i * j.row_stride + j.col_stride] = (double)i;
  }
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* user, const double* b, size_t p, double* mean, size_t n) {
  (void)user;
  (void)b;
  (void)p;
  (void)mean;
  (void)n;
  return datamunge_error(DATAMUNGE_IO_ERROR, "model unavailable");
}

int main(void) {
  const double y[] = {2, 3, 4};
  const double start = 1;
  double b[2], cov[4], fitted[4], res[4];
  datamunge_stats_NonlinearLeastSquaresOptions o = datamunge_stats_NonlinearLeastSquaresOptions_default();
  datamunge_stats_NonlinearProfileRequest req = {0, {0.95, -INFINITY, INFINITY, 1, 1e-8, 64, 128}};
  o.profiles = &req;
  o.profiles_size = 1;
  datamunge_stats_ProfileLikelihoodInterval iv;
  datamunge_stats_NonlinearLeastSquaresResult r;
  CHECK_OK(datamunge_stats_nonlinear_least_squares(y, 3, &start, 1, constant, NULL, &o, b,
                                                   datamunge_mat_f64_of(cov, 1, 1), fitted, res, &iv, &r));
  CHECK_NEAR(b[0], 3, 1e-9);
  CHECK_NEAR(r.residual_sum_squares, 2, 1e-9);
  CHECK_NEAR(r.residual_variance, 1, 1e-9);
  CHECK_NEAR(cov[0], 1.0 / 3, 1e-8);
  CHECK_NEAR(res[0], -1, 1e-9);
  CHECK(iv.lower.value < 3 && iv.upper.value > 3);
  CHECK_NEAR(iv.lower.value + iv.upper.value, 6, 1e-6); /* symmetric profile */

  /* Exact straight line, with and without an analytic Jacobian; profiling needs positive SSE. */
  const double z[] = {1, 3, 5, 7};
  const double start2[] = {0, 0};
  o.profiles_size = 0;
  CHECK_OK(datamunge_stats_nonlinear_least_squares(z, 4, start2, 2, line, NULL, &o, b,
                                                   datamunge_mat_f64_of(cov, 2, 2), fitted, res, NULL, &r));
  CHECK_NEAR(b[0], 1, 1e-6);
  CHECK_NEAR(b[1], 2, 1e-6);
  o.jacobian = line_jacobian;
  CHECK_OK(datamunge_stats_nonlinear_least_squares(z, 4, start2, 2, line, NULL, &o, b,
                                                   datamunge_mat_f64_of(cov, 2, 2), fitted, res, NULL, &r));
  CHECK_NEAR(b[1], 2, 1e-6);
  o.profiles_size = 1;
  CHECK_STATUS(datamunge_stats_nonlinear_least_squares(z, 4, start2, 2, line, NULL, &o, b,
                                                       datamunge_mat_f64_of(cov, 2, 2), fitted, res, &iv, &r),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "nonlinear_least_squares: positive residual dispersion is needed for profiling");
  o = datamunge_stats_NonlinearLeastSquaresOptions_default();

  CHECK_STATUS(datamunge_stats_nonlinear_least_squares(y, 1, &start, 1, constant, NULL, &o, b,
                                                       datamunge_mat_f64_of(cov, 1, 1), fitted, res, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nonlinear_least_squares: invalid response, parameters, weights, or controls");
  CHECK_STATUS(datamunge_stats_nonlinear_least_squares(y, 3, &start, 1, failing, NULL, &o, b,
                                                       datamunge_mat_f64_of(cov, 1, 1), fitted, res, NULL, &r),
               DATAMUNGE_IO_ERROR);
  return check_finish();
}
