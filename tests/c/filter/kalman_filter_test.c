/** @file kalman_filter_test.c
 *  @brief The C Kalman filter: scalar closed forms, sequences, RTS smoothing and error codes. */
#include <datamunge/filter/kalman_filter.h>

#include "../check.h"

int main(void) {
  const double F = 1, H = 1, Q = 1, R = 1;
  datamunge_filter_KalmanModel k = {&F, &H, &Q, &R, 1, 1};
  CHECK_OK(datamunge_filter_kalman_check_shapes(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1));
  CHECK_STATUS(datamunge_filter_kalman_check_shapes(1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KalmanFilter: H must have n columns");

  /* Random walk, x0 = 0, P0 = 1: predict gives P = 2; update with z = 1 gives K = 2/3. */
  double x = 0, P = 1;
  CHECK_OK(datamunge_filter_kalman_predict(&k, &x, &P));
  CHECK(x == 0 && P == 2);
  const double z1 = 1;
  CHECK_OK(datamunge_filter_kalman_update(&k, &z1, 1, &x, &P));
  CHECK_NEAR(x, 2.0 / 3.0, 1e-15);
  CHECK_NEAR(P, 2.0 / 3.0, 1e-15);
  CHECK_STATUS(datamunge_filter_kalman_update(&k, &z1, 2, &x, &P), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KalmanFilter::update: z size must match H.rows()");

  /* Sequence: same first step as above. */
  const double za = 1, zb = 2;
  const double* zs[] = {&za, &zb};
  const size_t sizes[] = {1, 1};
  double x2 = 0, P2 = 1, xs[2], Ps[2];
  CHECK_OK(datamunge_filter_kalman_filter(&k, zs, sizes, 2, &x2, &P2, xs, Ps));
  CHECK_NEAR(xs[0], 2.0 / 3.0, 1e-15);
  CHECK(xs[1] == x2 && Ps[1] == P2);

  double x3 = 0, P3 = 1, xf[2], Pf[2], xsm[2], Psm[2];
  CHECK_OK(datamunge_filter_kalman_smooth(&k, zs, sizes, 2, &x3, &P3, xf, Pf, xsm, Psm));
  CHECK(xf[0] == xs[0] && xf[1] == xs[1]);
  CHECK(xsm[1] == xf[1] && Psm[1] == Pf[1]);
  CHECK(Psm[0] <= Pf[0]); /* smoothing reduces the variance in this exact model */
  CHECK(xsm[0] > xf[0]);  /* the later, larger measurement pulls the first state up */

  /* Singular innovation covariance: H = 0 and R = 0. */
  const double zero = 0;
  datamunge_filter_KalmanModel s = {&F, &zero, &Q, &zero, 1, 1};
  double x4 = 0, P4 = 1;
  CHECK(datamunge_filter_kalman_update(&s, &z1, 1, &x4, &P4) != DATAMUNGE_OK);
  CHECK(x4 == 0 && P4 == 1); /* unchanged on failure */
  return check_finish();
}
