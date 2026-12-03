/// @file orientation.cpp
/// @brief Exact determinant signs (wrapper over datamunge/geometry/orientation.h).
#include <datamunge/geometry/orientation.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/orientation.h>

/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::geometry {
namespace {
/// @brief Copy a C++ point into the C record.
datamunge_geometry_Point2D cp(const Point2D& p) { return {p.x, p.y}; }
} // namespace
int orientation_sign(const Point2D& a, const Point2D& b, const Point2D& c) {
  int out = 0;
  base::check(datamunge_geometry_orientation_sign(cp(a), cp(b), cp(c), &out));
  return out;
}
int cross_difference_sign(const Point2D& a, const Point2D& b, const Point2D& p, const Point2D& q) {
  int out = 0;
  base::check(datamunge_geometry_cross_difference_sign(cp(a), cp(b), cp(p), cp(q), &out));
  return out;
}
long double cross_difference_ratio(
    const Point2D& a,
    const Point2D& b,
    const Point2D& p,
    const Point2D& q,
    const Point2D& c,
    const Point2D& d,
    const Point2D& r,
    const Point2D& t) {
  long double out = 0;
  base::check(
      datamunge_geometry_cross_difference_ratio(cp(a), cp(b), cp(p), cp(q), cp(c), cp(d), cp(r), cp(t), &out));
  return out;
}
} // namespace datamunge::geometry
