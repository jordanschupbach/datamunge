/// @file
/// @brief Exact circumcircle determinant sign (wrapper over datamunge/geometry/incircle.h).
#include <datamunge/geometry/incircle.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/incircle.h>

namespace datamunge::geometry {
int incircle_sign(const Point2D& a,const Point2D& b,const Point2D& c,const Point2D& d) {
  int out = 0;
  base::check(datamunge_geometry_incircle_sign({a.x, a.y}, {b.x, b.y}, {c.x, c.y}, {d.x, d.y}, &out));
  return out;
}
} // namespace datamunge::geometry
