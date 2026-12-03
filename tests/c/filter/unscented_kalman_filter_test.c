/* C tests for datamunge/filter/unscented_kalman_filter.h. */
#include <datamunge/filter/unscented_kalman_filter.h>

#include "../check.h"
#include "nonlinear_test_util.h"

int main(void) {
  test_fn f = {1.0, 0, 0, -1}, h = {1.0, 0, 0, -1};
  const double one = 1.0, x0 = 0.0, P0 = 5.0, R = 3.0;
  datamunge_filter_UnscentedKalmanFilter k;
  /* Linear identity model: the unscented transform is exact (P = 6, then x = 2, P = 2). */
  CHECK_OK(datamunge_filter_UnscentedKalmanFilter_init(test_fn_vf(&f), test_fn_vf(&h), &one, 1, 1, &R, 1, 1, &x0, 1,
                                                       &P0, 1, 1, 1.0, 2.0, 0.0, &k));
  CHECK_OK(datamunge_filter_UnscentedKalmanFilter_predict(&k));
  CHECK(f.calls == 3); /* 2n + 1 sigma points */
  CHECK_NEAR(k.x[0], 0.0, 1e-12);
  CHECK_NEAR(k.P[0], 6.0, 1e-9);
  {
    const double z = 3.0;
    CHECK_OK(datamunge_filter_UnscentedKalmanFilter_update(&k, &z, 1));
    CHECK_NEAR(k.x[0], 2.0, 1e-9);
    CHECK_NEAR(k.P[0], 2.0, 1e-9);
  }
  {
    datamunge_filter_UnscentedKalmanFilter c;
    CHECK_OK(datamunge_filter_UnscentedKalmanFilter_clone(&k, &c));
    CHECK(c.x[0] == k.x[0] && c.P[0] == k.P[0]);
    datamunge_filter_UnscentedKalmanFilter_free(&c);
  }
  {
    const double z2[2] = {1, 2};
    CHECK_STATUS(datamunge_filter_UnscentedKalmanFilter_update(&k, z2, 2), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "UnscentedKalmanFilter::update: z size must match h(x)'s output size");
  }
  {
    const double before = k.x[0];
    f.fail_at = f.calls + 2;
    CHECK_STATUS(datamunge_filter_UnscentedKalmanFilter_predict(&k), DATAMUNGE_DOMAIN_ERROR);
    CHECK(k.x[0] == before);
  }
  f.out_size = 2;
  f.fail_at = -1;
  CHECK_STATUS(datamunge_filter_UnscentedKalmanFilter_predict(&k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DenseMatrix::operator+: shape mismatch");
  CHECK(k.x_size == 2);
  datamunge_filter_UnscentedKalmanFilter_free(&k);
  CHECK_STATUS(datamunge_filter_UnscentedKalmanFilter_init(test_fn_vf(&f), test_fn_vf(&h), &one, 1, 1, &R, 1, 1, &x0, 1,
                                                           &P0, 1, 1, 0.0, 2.0, 0.0, &k),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UnscentedKalmanFilter: alpha must be positive");
  CHECK_STATUS(datamunge_filter_UnscentedKalmanFilter_init(test_fn_vf(&f), test_fn_vf(&h), &one, 1, 1, &R, 1, 1, &x0, 1,
                                                           &P0, 2, 1, 1.0, 2.0, 0.0, &k),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UnscentedKalmanFilter: P0 must be n x n");
  return check_finish();
}
