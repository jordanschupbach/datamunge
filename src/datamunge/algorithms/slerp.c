/** @file slerp.c
 *  @brief Scale-safe quaternion interpolation producer. */
#include <datamunge/algorithms/slerp.h>

#include <math.h>

static datamunge_status finite4(const double q[4]) {
  for (int i = 0; i < 4; ++i)
    if (!isfinite(q[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quaternion: finite components");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_quat_dot(const double a[4], const double b[4], double* out) {
  DATAMUNGE_TRY(finite4(a));
  DATAMUNGE_TRY(finite4(b));
  const double x = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "quaternion: dot range");
  *out = x;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_quat_norm(const double q[4], double* out) {
  DATAMUNGE_TRY(finite4(q));
  const double x = hypot(hypot(q[0], q[1]), hypot(q[2], q[3]));
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "quaternion: norm range");
  *out = x;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_quat_normalize(const double q[4], double out[4]) {
  DATAMUNGE_TRY(finite4(q));
  double scale = 0;
  for (int i = 0; i < 4; ++i) {
    const double a = fabs(q[i]);
    if (scale < a) scale = a;
  }
  if (scale == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quaternion: zero rotation");
  double value[4];
  for (int i = 0; i < 4; ++i) value[i] = q[i] / scale;
  double norm;
  DATAMUNGE_TRY(datamunge_algorithms_quat_norm(value, &norm));
  for (int i = 0; i < 4; ++i) out[i] = value[i] / norm;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_quat_angle_between(const double a[4], const double b[4], double* out) {
  double x[4], y[4], d;
  DATAMUNGE_TRY(datamunge_algorithms_quat_normalize(a, x));
  DATAMUNGE_TRY(datamunge_algorithms_quat_normalize(b, y));
  DATAMUNGE_TRY(datamunge_algorithms_quat_dot(x, y, &d));
  if (d < 0)
    for (int i = 0; i < 4; ++i) y[i] = -y[i];
  double diff[4], sum[4], nd, ns;
  for (int i = 0; i < 4; ++i) {
    diff[i] = x[i] - y[i];
    sum[i] = x[i] + y[i];
  }
  DATAMUNGE_TRY(datamunge_algorithms_quat_norm(diff, &nd));
  DATAMUNGE_TRY(datamunge_algorithms_quat_norm(sum, &ns));
  *out = 4 * atan2(nd, ns);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_quat_z_rotation(double angle, double out[4]) {
  if (!isfinite(angle)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quaternion: finite angle");
  out[0] = cos(angle / 2);
  out[1] = 0;
  out[2] = 0;
  out[3] = sin(angle / 2);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_slerp_run(const double q0[4], const double q1[4], double t,
                                                datamunge_algorithms_SlerpRun* r) {
  if (!isfinite(t) || t < 0 || t > 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "slerp: fraction");
  datamunge_algorithms_SlerpRun x = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, 0, 0, 0, 0, false, false};
  DATAMUNGE_TRY(datamunge_algorithms_quat_normalize(q0, x.start));
  DATAMUNGE_TRY(datamunge_algorithms_quat_normalize(q1, x.target));
  double dot;
  DATAMUNGE_TRY(datamunge_algorithms_quat_dot(x.start, x.target, &dot));
  if (dot < 0) {
    x.sign_flipped = true;
    for (int i = 0; i < 4; ++i) x.target[i] = -x.target[i];
    dot = -dot;
  }
  x.dot = dot < 0. ? 0. : (1. < dot ? 1. : dot);
  x.omega = acos(x.dot);
  x.normalized_linear = x.dot > 0.9995;
  if (x.normalized_linear) {
    x.first_weight = 1 - t;
    x.second_weight = t;
  } else {
    x.first_weight = sin((1 - t) * x.omega) / sin(x.omega);
    x.second_weight = sin(t * x.omega) / sin(x.omega);
  }
  double v[4];
  for (int i = 0; i < 4; ++i) v[i] = x.first_weight * x.start[i] + x.second_weight * x.target[i];
  DATAMUNGE_TRY(datamunge_algorithms_quat_normalize(v, x.value));
  *r = x;
  return DATAMUNGE_OK;
}
