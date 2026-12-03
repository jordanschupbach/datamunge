/** @file sturm_test.c
 *  @brief C tests for datamunge/algebra/sturm.h.
 */
#include "../check.h"

#include <datamunge/algebra/sturm.h>
#include <datamunge/base/alloc.h>

int main(void) {
  /* (x - 1)(x - 2)(x + 3) = x^3 - 7x + 6 */
  const double p[4] = {6.0, -7.0, 0.0, 1.0};
  datamunge_algebra_SturmSequence seq;
  CHECK_OK(datamunge_algebra_sturm_sequence(p, 4, &seq));
  /* p, p', -rem(p, p'), ...: the floating-point remainders need not drop exactly to degree 0. */
  CHECK(seq.count >= 4);
  CHECK(seq.offsets[0] == 0 && seq.offsets[1] == 4 && seq.offsets[2] == 7);
  CHECK(seq.coefficients[4] == -7.0 && seq.coefficients[6] == 3.0); /* p' = 3x^2 - 7 */
  CHECK(datamunge_algebra_sturm_sign_changes(&seq, -10.0) - datamunge_algebra_sturm_sign_changes(&seq, 10.0) == 3);
  datamunge_algebra_SturmSequence_free(&seq);
  CHECK(seq.coefficients == NULL);
  datamunge_algebra_SturmSequence_free(NULL);

  int count = -1;
  CHECK_OK(datamunge_algebra_sturm_root_count(p, 4, -10.0, 10.0, &count));
  CHECK(count == 3);
  CHECK_OK(datamunge_algebra_sturm_root_count(p, 4, 0.0, 1.5, &count));
  CHECK(count == 1);
  CHECK_OK(datamunge_algebra_sturm_root_count(p, 4, 1.0, 2.0, &count)); /* (1, 2] holds only 2 */
  CHECK(count == 1);

  CHECK(datamunge_algebra_cauchy_root_bound(p, 4) == 8.0);
  const double k[1] = {5.0};
  CHECK(datamunge_algebra_cauchy_root_bound(k, 1) == 0.0);

  datamunge_algebra_RealRootIntervals iv;
  CHECK_OK(datamunge_algebra_isolate_real_roots(p, 4, &iv));
  CHECK(iv.count == 3);
  datamunge_algebra_RealRootIntervals_free(&iv);
  CHECK_OK(datamunge_algebra_isolate_real_roots(k, 1, &iv));
  CHECK(iv.count == 0 && iv.lower == NULL);

  double* roots = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algebra_real_roots(p, 4, 1e-12, &roots, &n));
  CHECK(n == 3);
  int seen1 = 0, seen2 = 0, seen3 = 0;
  for (size_t i = 0; i < n; ++i) {
    if (fabs(roots[i] - 1.0) < 1e-9) seen1 = 1;
    if (fabs(roots[i] - 2.0) < 1e-9) seen2 = 1;
    if (fabs(roots[i] + 3.0) < 1e-9) seen3 = 1;
  }
  CHECK(seen1 && seen2 && seen3);
  datamunge_free(roots);

  /* x^2 + 1 has no real roots. */
  const double q[3] = {1.0, 0.0, 1.0};
  CHECK_OK(datamunge_algebra_real_roots(q, 3, 1e-10, &roots, &n));
  CHECK(n == 0 && roots == NULL);

  const double lin[2] = {-2.0, 1.0};
  CHECK_NEAR(datamunge_algebra_refine_root(lin, 2, 0.0, 3.0, 1e-12), 2.0, 1e-11);
  CHECK(datamunge_algebra_refine_root(lin, 2, 0.0, 4.0, 1e-12) == 2.0); /* exact midpoint hit */
  return check_finish();
}
