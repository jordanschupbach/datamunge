/* C tests for datamunge/filter/ensemble_kalman_filter.h. */
#include <datamunge/filter/ensemble_kalman_filter.h>

#include "../check.h"
#include "nonlinear_test_util.h"

int main(void) {
  test_fn f = {1.0, 0, 0, -1}, h = {1.0, 0, 0, -1};
  const double Q = 0.01, x0 = 0.0, P0 = 1.0, R = 0.5;
  datamunge_filter_EnsembleKalmanFilter k, c;
  double mean = 0, var = 0;
  CHECK_OK(datamunge_filter_EnsembleKalmanFilter_init(test_fn_vf(&f), test_fn_vf(&h), &Q, 1, 1, &R, 1, 1, &x0, 1, &P0,
                                                      1, 1, 2000, 42, &k));
  CHECK(k.ensemble_size == 2000);
  CHECK_OK(datamunge_filter_EnsembleKalmanFilter_state(&k, &mean));
  CHECK_OK(datamunge_filter_EnsembleKalmanFilter_covariance(&k, &var));
  CHECK_NEAR(mean, 0.0, 0.1);
  CHECK_NEAR(var, 1.0, 0.1);
  CHECK_OK(datamunge_filter_EnsembleKalmanFilter_clone(&k, &c));
  CHECK_OK(datamunge_filter_EnsembleKalmanFilter_predict(&k));
  CHECK_OK(datamunge_filter_EnsembleKalmanFilter_predict(&c));
  CHECK(k.members[7][0] == c.members[7][0]); /* clone copies the random stream */
  {
    const double z = 2.0;
    double mean2 = 0, var2 = 0;
    CHECK_OK(datamunge_filter_EnsembleKalmanFilter_update(&k, &z, 1));
    CHECK_OK(datamunge_filter_EnsembleKalmanFilter_state(&k, &mean2));
    CHECK_OK(datamunge_filter_EnsembleKalmanFilter_covariance(&k, &var2));
    /* Kalman: prior var 1.01, gain 1.01/1.51, posterior mean 1.338, var 0.334. */
    CHECK_NEAR(mean2, 2.0 * 1.01 / 1.51, 0.1);
    CHECK_NEAR(var2, 1.01 * 0.5 / 1.51, 0.06);
  }
  {
    const double z2[2] = {1, 2};
    CHECK_STATUS(datamunge_filter_EnsembleKalmanFilter_update(&k, z2, 2), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "EnsembleKalmanFilter::update: z size must match h(x)'s output size");
  }
  f.out_size = 2;
  CHECK_STATUS(datamunge_filter_EnsembleKalmanFilter_predict(&c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DenseMatrix::operator*: cols != rhs.rows");
  CHECK(c.member_sizes[0] == 2 && c.member_sizes[1] == 1); /* first member replaced, as in C++ */
  CHECK_STATUS(datamunge_filter_EnsembleKalmanFilter_state(&c, &mean), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "EnsembleKalmanFilter: members differ in size");
  datamunge_filter_EnsembleKalmanFilter_free(&c);
  datamunge_filter_EnsembleKalmanFilter_free(&k);
  CHECK_STATUS(datamunge_filter_EnsembleKalmanFilter_init(test_fn_vf(&f), test_fn_vf(&h), &Q, 1, 1, &R, 1, 1, &x0, 1,
                                                          &P0, 1, 1, 1, 42, &k),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "EnsembleKalmanFilter: ensemble_size must be at least 2");
  CHECK_STATUS(datamunge_filter_EnsembleKalmanFilter_init(test_fn_vf(&f), test_fn_vf(&h), &Q, 1, 1, &R, 1, 1, &x0, 1,
                                                          &P0, 1, 2, 5, 42, &k),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "EnsembleKalmanFilter: P0 must be n x n");
  return check_finish();
}
