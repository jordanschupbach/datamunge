/** @file information_filter_test.c
 *  @brief C tests of the information filter (datamunge/filter/information_filter.h), checked
 *         against the covariance-form Kalman filter.
 */
#include <datamunge/filter/information_filter.h>
#include <datamunge/filter/kalman_filter.h>

#include "../check.h"

int main(void) {
  /* Constant-velocity model observed in position. */
  const double F[4] = {1, 1, 0, 1}, H[2] = {1, 0}, Q[4] = {.01, 0, 0, .01}, R[1] = {.5};
  const double x0[2] = {0, 1}, P0[4] = {2, 0, 0, 2};
  datamunge_filter_InformationFilter f;
  CHECK_OK(datamunge_filter_InformationFilter_init(F, 2, 2, H, 1, 2, Q, 2, 2, R, 1, 1, x0, 2, P0, 2, 2, &f));
  double x[2], P[4];
  CHECK_OK(datamunge_filter_InformationFilter_state(&f, x));
  CHECK_NEAR(x[0], 0, 1e-15);
  CHECK_NEAR(x[1], 1, 1e-15);

  const double zv[3] = {1.2, 1.9, 3.1};
  const double* z[3] = {&zv[0], &zv[1], &zv[2]};
  const size_t sizes[3] = {1, 1, 1};
  double xs[6], Ps[12];
  CHECK_OK(datamunge_filter_InformationFilter_filter(&f, z, sizes, 3, xs, Ps));

  const datamunge_filter_KalmanModel model = {F, H, Q, R, 2, 1};
  double kx[2] = {0, 1}, kP[4] = {2, 0, 0, 2}, kxs[6], kPs[12];
  CHECK_OK(datamunge_filter_kalman_filter(&model, z, sizes, 3, kx, kP, kxs, kPs));
  int close = 1;
  for (int i = 0; i < 6; ++i)
    if (fabs(xs[i] - kxs[i]) > 1e-10) close = 0;
  for (int i = 0; i < 12; ++i)
    if (fabs(Ps[i] - kPs[i]) > 1e-10) close = 0;
  CHECK(close);
  CHECK_OK(datamunge_filter_InformationFilter_covariance(&f, P));
  CHECK_NEAR(P[1], P[2], 1e-12);

  const double bad[2] = {1, 2};
  CHECK_STATUS(datamunge_filter_InformationFilter_update(&f, bad, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "InformationFilter::update: z size must match H.rows()");
  datamunge_filter_InformationFilter_free(&f);

  CHECK_STATUS(datamunge_filter_InformationFilter_init(F, 2, 2, H, 1, 2, Q, 2, 2, R, 1, 1, x0, 1, P0, 2, 2, &f),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "InformationFilter: F must be n x n where n = x0.size()");
  const double singular[4] = {0, 0, 0, 0};
  CHECK_STATUS(datamunge_filter_InformationFilter_init(F, 2, 2, H, 1, 2, Q, 2, 2, R, 1, 1, x0, 2, singular, 2, 2, &f),
               DATAMUNGE_RUNTIME_ERROR);
  return check_finish();
}
