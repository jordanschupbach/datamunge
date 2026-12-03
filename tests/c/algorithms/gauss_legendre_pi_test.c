/** @file gauss_legendre_pi_test.c
 *  @brief C tests for datamunge/algorithms/gauss_legendre_pi.h. */
#include <datamunge/algorithms/gauss_legendre_pi.h>
#include <float.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const double pi = 3.141592653589793;
  CHECK(datamunge_algorithms_gauss_legendre_pi_limit() == DBL_MAX_EXP);
  double v = 0;
  CHECK_OK(datamunge_algorithms_gauss_legendre_pi(3, &v));
  CHECK(fabs(v - pi) < 1e-14);
  CHECK_OK(datamunge_algorithms_gauss_legendre_pi(0, &v));
  CHECK(fabs(v - 2.914213562373095) < 1e-15);
  double w = 0;
  CHECK_OK(datamunge_algorithms_gauss_legendre_pi(-4, &w));
  CHECK(w == v);
  CHECK_STATUS(datamunge_algorithms_gauss_legendre_pi(DBL_MAX_EXP + 1, &v), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_GaussLegendreRun r;
  CHECK_OK(datamunge_algorithms_gauss_legendre_pi_run(6, &r));
  CHECK(r.iterations == 6 && r.work.square_roots == 7 && r.work.estimate_evaluations == 7);
  CHECK(r.first_unchanged_estimate > 0 && r.first_unchanged_estimate <= 6 && r.final.p == 64);
  CHECK_OK(datamunge_algorithms_gauss_legendre_pi_run(DBL_MAX_EXP, &r));
  CHECK(isinf(r.final.p));

  datamunge_algorithms_GaussLegendreTrace t;
  CHECK_OK(datamunge_algorithms_gauss_legendre_pi_trace(4, 0, &t));
  CHECK(t.step_count == 4 && t.captured_records == 5 && t.steps[0].before.a == 1 && t.steps[3].iteration == 4);
  CHECK(t.steps[0].after.a == 0.5 * (1 + 1 / sqrt(2.0)) && t.steps[3].estimate == t.run.value);
  datamunge_algorithms_GaussLegendreTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_gauss_legendre_pi_trace(4, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Gauss-Legendre whole record quota");

  datamunge_algorithms_PiReferenceAccuracy a;
  CHECK_OK(datamunge_algorithms_pi_reference_accuracy(pi, &a));
  CHECK(a.rounded_absolute_error == 0 && !a.has_rounded_log_error && a.rounded_ulp_offset == 0);
  CHECK_OK(datamunge_algorithms_pi_reference_accuracy(nextafter(pi, 4), &a));
  CHECK(a.rounded_ulp_offset == 1 && a.has_rounded_log_error);
  CHECK_STATUS(datamunge_algorithms_pi_reference_accuracy(NAN, &a), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
