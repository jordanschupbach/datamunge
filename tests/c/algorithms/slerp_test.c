/** @file slerp_test.c
 *  @brief The C quaternion helpers and slerp: unit results, midpoints, sign flips and errors. */
#include <datamunge/algorithms/slerp.h>

#include <math.h>

#include "../check.h"

int main(void) {
  const double pi = 3.14159265358979323846;
  double a[4], b[4], x = 0;
  CHECK_OK(datamunge_algorithms_quat_z_rotation(0, a));
  CHECK_OK(datamunge_algorithms_quat_z_rotation(pi / 2, b));
  CHECK(a[0] == 1 && a[3] == 0);
  CHECK_OK(datamunge_algorithms_quat_angle_between(a, b, &x));
  CHECK(fabs(x - pi / 2) < 1e-12);

  datamunge_algorithms_SlerpRun r;
  CHECK_OK(datamunge_algorithms_slerp_run(a, b, 0.5, &r));
  CHECK(!r.sign_flipped && !r.normalized_linear && fabs(r.omega - pi / 4) < 1e-12);
  CHECK(fabs(r.value[0] - cos(pi / 8)) < 1e-12 && fabs(r.value[3] - sin(pi / 8)) < 1e-12);
  CHECK(fabs(r.first_weight - r.second_weight) < 1e-12);

  const double big[4] = {1e308, 1e308, 0, 0}, neg[4] = {-1, 0, 0, 0}, one[4] = {1, 0, 0, 0};
  CHECK_OK(datamunge_algorithms_quat_normalize(big, b));
  CHECK(fabs(b[0] - sqrt(0.5)) < 1e-15 && fabs(b[1] - sqrt(0.5)) < 1e-15);
  CHECK_STATUS(datamunge_algorithms_quat_norm(big, &x), DATAMUNGE_OK);
  CHECK(isfinite(x));
  const double huge[4] = {1.7e308, 1.7e308, 0, 0};
  CHECK_STATUS(datamunge_algorithms_quat_norm(huge, &x), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "quaternion: norm range");
  CHECK_STATUS(datamunge_algorithms_quat_dot(huge, huge, &x), DATAMUNGE_OVERFLOW);
  CHECK_OK(datamunge_algorithms_slerp_run(one, neg, 0.25, &r));
  CHECK(r.sign_flipped && r.normalized_linear && r.dot == 1 && r.value[0] == 1);

  const double zero[4] = {0, 0, 0, 0}, nan4[4] = {NAN, 0, 0, 1};
  CHECK_STATUS(datamunge_algorithms_quat_normalize(zero, b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quaternion: zero rotation");
  CHECK_STATUS(datamunge_algorithms_quat_normalize(nan4, b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quaternion: finite components");
  CHECK_STATUS(datamunge_algorithms_slerp_run(one, one, 1.5, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "slerp: fraction");
  CHECK_STATUS(datamunge_algorithms_quat_z_rotation(INFINITY, b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quaternion: finite angle");
  return check_finish();
}
