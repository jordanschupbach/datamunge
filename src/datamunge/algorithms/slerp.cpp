/// @file slerp.cpp
/// @brief C++ wrappers over the C scale-safe quaternion interpolation producer (slerp.h).
#include <datamunge/algorithms/slerp.h>
#include <datamunge/algorithms/slerp.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical checked native producers and owned values.
namespace datamunge::algorithms {
double quat_dot(const Quaternion& a, const Quaternion& b) {
  double out = 0;
  base::check(datamunge_algorithms_quat_dot(a.data(), b.data(), &out));
  return out;
}
double quat_norm(const Quaternion& q) {
  double out = 0;
  base::check(datamunge_algorithms_quat_norm(q.data(), &out));
  return out;
}
Quaternion quat_normalize(const Quaternion& q) {
  Quaternion value{};
  base::check(datamunge_algorithms_quat_normalize(q.data(), value.data()));
  return value;
}
double quat_angle_between(const Quaternion& a, const Quaternion& b) {
  double out = 0;
  base::check(datamunge_algorithms_quat_angle_between(a.data(), b.data(), &out));
  return out;
}
Quaternion quat_z_rotation(double angle) {
  Quaternion value{};
  base::check(datamunge_algorithms_quat_z_rotation(angle, value.data()));
  return value;
}
SlerpRun slerp_run(Quaternion q0, Quaternion q1, double t) {
  datamunge_algorithms_SlerpRun c{};
  base::check(datamunge_algorithms_slerp_run(q0.data(), q1.data(), t, &c));
  SlerpRun r;
  for (std::size_t i = 0; i < 4; ++i) {
    r.start[i]  = c.start[i];
    r.target[i] = c.target[i];
    r.value[i]  = c.value[i];
  }
  r.dot               = c.dot;
  r.omega             = c.omega;
  r.first_weight      = c.first_weight;
  r.second_weight     = c.second_weight;
  r.sign_flipped      = c.sign_flipped;
  r.normalized_linear = c.normalized_linear;
  return r;
}
SlerpRun slerp_trace(Quaternion q0, Quaternion q1, double t) {
  return slerp_run(q0, q1, t);
}
Quaternion slerp(Quaternion q0, Quaternion q1, double t) {
  return slerp_run(q0, q1, t).value;
}
} // namespace datamunge::algorithms
