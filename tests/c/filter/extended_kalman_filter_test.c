/* C tests for datamunge/filter/extended_kalman_filter.h. */
#include <datamunge/filter/extended_kalman_filter.h>

#include "../check.h"
#include "nonlinear_test_util.h"

int main(void) {
  test_fn f = {1.0, 0, 0, -1}, h = {1.0, 0, 0, -1};
  const double one = 1.0, x0 = 0.0, P0 = 5.0, R = 3.0;
  datamunge_filter_ExtendedKalmanFilter k;
  /* Linear identity model: matches the linear Kalman filter (P = 5 + 1 = 6, K = 6/9). */
  CHECK_OK(datamunge_filter_ExtendedKalmanFilter_init(test_fn_vf(&f), test_fn_vf(&h), &one, 1, 1, &R, 1, 1, &x0, 1,
                                                      &P0, 1, 1, 1e-5, &k));
  CHECK_OK(datamunge_filter_ExtendedKalmanFilter_predict(&k));
  CHECK_NEAR(k.P[0], 6.0, 1e-9);
  CHECK(f.calls == 4); /* f(x), f(x+h), f(x-h), then f(x) */
  {
    const double z = 3.0;
    CHECK_OK(datamunge_filter_ExtendedKalmanFilter_update(&k, &z, 1));
    CHECK_NEAR(k.x[0], 2.0, 1e-9);
    CHECK_NEAR(k.P[0], 2.0, 1e-9);
  }
  {
    datamunge_filter_ExtendedKalmanFilter c;
    CHECK_OK(datamunge_filter_ExtendedKalmanFilter_clone(&k, &c));
    CHECK(c.x[0] == k.x[0] && c.P[0] == k.P[0] && c.x != k.x);
    datamunge_filter_ExtendedKalmanFilter_free(&c);
  }
  {
    const double z2[2] = {1, 2};
    CHECK_STATUS(datamunge_filter_ExtendedKalmanFilter_update(&k, z2, 2), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "ExtendedKalmanFilter::update: z size must match h(x)'s output size");
  }
  /* A failing callback leaves the state unchanged and passes its status through. */
  {
    const double before = k.x[0];
    f.fail_at = f.calls + 2;
    CHECK_STATUS(datamunge_filter_ExtendedKalmanFilter_predict(&k), DATAMUNGE_DOMAIN_ERROR);
    CHECK(k.x[0] == before);
  }
  /* f changing the state size: x is replaced, then P fails with the DenseMatrix message. */
  f.out_size = 2;
  f.fail_at = -1;
  CHECK_STATUS(datamunge_filter_ExtendedKalmanFilter_predict(&k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DenseMatrix::operator+: shape mismatch");
  CHECK(k.x_size == 2);
  datamunge_filter_ExtendedKalmanFilter_free(&k);
  datamunge_filter_ExtendedKalmanFilter_free(NULL);

  {
    double* J = NULL;
    size_t m = 0;
    test_fn g = {2.0, 0, 0, -1};
    const datamunge_filter_VectorFunction vf = test_fn_vf(&g);
    const double x[2] = {1, 2};
    CHECK_OK(datamunge_filter_numerical_jacobian(&vf, x, 2, 1e-3, &J, &m));
    CHECK(m == 2);
    CHECK_NEAR(J[0], 2.0, 1e-9);
    CHECK_NEAR(J[1], 0.0, 1e-9);
    CHECK_NEAR(J[3], 2.0, 1e-9);
    datamunge_free(J);
  }
  CHECK_STATUS(datamunge_filter_ExtendedKalmanFilter_init(test_fn_vf(&f), test_fn_vf(&h), &one, 1, 1, &R, 1, 1, &x0, 1,
                                                          &P0, 1, 1, 0.0, &k),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ExtendedKalmanFilter: jacobian_step must be positive");
  CHECK_STATUS(datamunge_filter_ExtendedKalmanFilter_init(test_fn_vf(&f), test_fn_vf(&h), &one, 1, 1, &R, 1, 1, &x0, 2,
                                                          &P0, 1, 1, 1e-5, &k),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ExtendedKalmanFilter: Q must be n x n where n = x0.size()");
  return check_finish();
}
