/** @file gmm_estimation_test.c
 *  @brief C tests for the generalized method of moments (gmm_estimation.h). */
#include <datamunge/stats/gmm_estimation.h>

#include "../check.h"

#include <math.h>

static const double X[6] = {1, 2, 4, 3, 5, 6};
static double G[12];
static int calls_outside = 0;

/* Moments x - theta (and (x - theta) * x when the user flag asks for two). */
static datamunge_status moments(void* user, const double* theta, size_t k, datamunge_cmat_f64* out) {
  const int q = *(const int*)user;
  (void)k;
  if (theta[0] > 100) {
    ++calls_outside;
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "outside");
  }
  for (int i = 0; i < 6; ++i) {
    G[i * q] = X[i] - theta[0];
    if (q == 2) G[i * q + 1] = (X[i] - theta[0]) * X[i];
  }
  *out = datamunge_cmat_f64_of(G, 6, (size_t)q);
  return DATAMUNGE_OK;
}

int main(void) {
  int q = 1;
  const datamunge_stats_GmmMoments m = {moments, NULL, &q};
  datamunge_stats_GmmOptions o = {DATAMUNGE_STATS_GMM_TWO_STEP, datamunge_cmat_f64_of(NULL, 0, 0), 1, 100, 1e-10, 0.95};
  const double start[1] = {0.5};
  datamunge_stats_GmmResult r;
  CHECK_OK(datamunge_stats_generalized_method_of_moments(&m, start, 1, &o, &r));
  /* Exactly identified: the sample mean, with variance s^2 / n (divisor n). */
  CHECK_NEAR(r.coefficients[0], 3.5, 1e-9);
  const double var = (2.5 * 2.5 + 1.5 * 1.5 + 0.25 + 0.25 + 2.25 + 6.25) / 6;
  CHECK_NEAR(r.covariance[0], var / 6, 1e-9);
  CHECK(r.df == 0 && r.j_statistic == 0 && r.j_p_value == 1 && r.steps == 1 && r.converged);
  CHECK_NEAR(r.upper[0] - r.lower[0], 2 * 1.959963984540054 * r.standard_errors[0], 1e-12);
  datamunge_stats_GmmResult_clear(&r);

  /* Overidentified two-step: J test is reported. */
  q = 2;
  CHECK_OK(datamunge_stats_generalized_method_of_moments(&m, start, 1, &o, &r));
  CHECK(r.q == 2 && r.df == 1 && r.steps == 2 && r.j_p_value >= 0 && r.j_p_value <= 1);
  datamunge_stats_GmmResult_clear(&r);

  /* Errors. */
  const double bad[1] = {NAN};
  CHECK_STATUS(datamunge_stats_generalized_method_of_moments(&m, bad, 1, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "generalized_method_of_moments: need a finite start");
  const datamunge_stats_GmmMoments none = {NULL, NULL, NULL};
  CHECK_STATUS(datamunge_stats_generalized_method_of_moments(&none, start, 1, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "generalized_method_of_moments: no moment function");
  const double far[1] = {200};
  CHECK_STATUS(datamunge_stats_generalized_method_of_moments(&m, far, 1, &o, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "outside");
  o.confidence = 1;
  CHECK_STATUS(datamunge_stats_generalized_method_of_moments(&m, start, 1, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(calls_outside == 1);
  return check_finish();
}
