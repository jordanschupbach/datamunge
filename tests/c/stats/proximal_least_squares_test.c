/* C tests for the private src/datamunge/stats/proximal_least_squares.h helpers. */
#include "../../../src/datamunge/stats/proximal_least_squares.h"

#include "../check.h"

#include <float.h>

/* Soft thresholding at lambda / curvature (the lasso proximal operator). */
static datamunge_status lasso_prox(long double* values, size_t count, long double curvature, void* userdata) {
  const long double lambda = *(const long double*)userdata;
  for (size_t j = 0; j < count; ++j) values[j] = datamunge_stats_proximal_soft_threshold(values[j], lambda / curvature);
  return DATAMUNGE_OK;
}

/* No penalty: the identity operator. */
static datamunge_status identity_prox(long double* values, size_t count, long double curvature, void* userdata) {
  (void)values, (void)count, (void)curvature, (void)userdata;
  return DATAMUNGE_OK;
}

/* Stationary when every gradient entry is below the tolerance. */
static datamunge_status small_gradient(const long double* beta, const long double* gradient, size_t count, bool* done,
                                       void* userdata) {
  (void)beta;
  const long double tolerance = *(const long double*)userdata;
  *done = true;
  for (size_t j = 0; j < count; ++j)
    if (fabsl(gradient[j]) > tolerance) *done = false;
  return DATAMUNGE_OK;
}

int main(void) {
  CHECK(datamunge_stats_proximal_soft_threshold(3.0L, 1.0L) == 2.0L);
  CHECK(datamunge_stats_proximal_soft_threshold(-3.0L, 1.0L) == -2.0L);
  CHECK(datamunge_stats_proximal_soft_threshold(0.5L, 1.0L) == 0.0L);
  double v = 0;
  CHECK_OK(datamunge_stats_proximal_output(1.5L, &v));
  CHECK(v == 1.5);
  CHECK_STATUS(datamunge_stats_proximal_output((long double)DBL_MAX * 2, &v), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "penalized least squares: value exceeds the finite reporting range");

  /* y = 1 + 2 x exactly on x = 0..3: centered working data, intercept = mean(y). */
  const double design[] = {0, 1, 2, 3};
  const double response[] = {1, 3, 5, 7};
  long double x[4], y[4], centers[1], scales[1], intercept = 0, curvature = 0;
  CHECK_OK(datamunge_stats_proximal_prepare(datamunge_cmat_f64_of(design, 4, 1), response, NULL, 0, false, x, y,
                                            centers, scales, &intercept, &curvature));
  CHECK(intercept == 4 && centers[0] == 1.5L && scales[0] == 1);
  /* Weights 1/4: x = (t - 1.5)/2, sum of squares 5/4. */
  CHECK(fabsl(x[0] + 0.75L) < 1e-18L && fabsl(curvature - 1.25L) < 1e-17L);
  CHECK(fabsl(y[3] - 1.5L) < 1e-17L);
  long double x2[4], y2[4], scales2[1];
  CHECK_OK(datamunge_stats_proximal_prepare(datamunge_cmat_f64_of(design, 4, 1), response, NULL, 0, true, x2, y2,
                                            centers, scales2, &intercept, &curvature));
  CHECK(curvature == 1 && fabsl(scales2[0] - sqrtl(1.25L)) < 1e-17L);

  const datamunge_stats_ProximalProblem problem = {x, 4, 1, y};
  long double beta[1] = {0}, loss = 0, gradient[1];
  CHECK_OK(datamunge_stats_proximal_evaluate(&problem, beta, 1, &loss, gradient));
  CHECK(fabsl(loss - 2.5L) < 1e-17L); /* working y = (-1.5, -0.5, 0.5, 1.5): half its squared norm */
  CHECK(fabsl(gradient[0] + 2.5L) < 1e-17L);

  /* Unpenalized solve recovers the slope 2. */
  long double tolerance = 1e-15L;
  size_t iterations = 0;
  bool converged = false;
  long double c = curvature = 1.25L;
  CHECK_OK(datamunge_stats_proximal_solve(&problem, beta, 1, &c, 100, identity_prox, NULL, small_gradient, &tolerance,
                                          &loss, gradient, &iterations, &converged));
  CHECK(converged && iterations >= 1);
  CHECK(fabsl(beta[0] - 2) < 1e-15L && loss < 1e-28L);
  /* The lasso at lambda shrinks the slope by lambda / curvature in one exact step. */
  long double lambda = 0.25L, origin[1] = {0}, grad0[1] = {-2.5L}, candidate[1];
  c = 1.25L;
  CHECK_OK(datamunge_stats_proximal_step(&problem, origin, grad0, 1, &c, lasso_prox, &lambda, candidate));
  CHECK(fabsl(candidate[0] - 1.8L) < 1e-17L && c == 1.25L);

  double prediction[2];
  const double rows[] = {10, -1};
  const double coef[] = {2};
  CHECK_OK(datamunge_stats_proximal_predict(datamunge_cmat_f64_of(rows, 2, 1), coef, 1, 1.0, prediction));
  CHECK(prediction[0] == 21 && prediction[1] == -1);
  CHECK_STATUS(datamunge_stats_proximal_predict(datamunge_cmat_f64_of(rows, 2, 1), coef, 0, 1.0, prediction),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "penalized least squares: invalid prediction dimensions or data");
  return check_finish();
}
