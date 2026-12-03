/// @file minimum_bounding_rectangle.cpp
/// @brief All-hull-edge rectangle scan (wrapper over datamunge/geometry/minimum_bounding_rectangle.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/minimum_bounding_rectangle.h>
#include <datamunge/geometry/minimum_bounding_rectangle.hpp>
namespace datamunge::geometry {
namespace {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D));
/// @brief C view of the points.
const datamunge_geometry_Point2D* cpoints(const std::vector<Point2D>& p) {
  return reinterpret_cast<const datamunge_geometry_Point2D*>(p.data());
}
/// @brief Owned copy of C points.
std::vector<Point2D> points_of(const datamunge_geometry_Point2D* p, std::size_t n) {
  std::vector<Point2D> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.push_back({p[i].x, p[i].y});
  return out;
}
/// @brief C++ copy of a C rectangle.
MinimumBoundingRectangle rect_of(const datamunge_geometry_MinimumBoundingRectangle& r) {
  return {points_of(r.corners, 4), r.width, r.height, r.area};
}
} // namespace
MinimumBoundingRectangle minimum_bounding_rectangle(const std::vector<Point2D>& p) {
  datamunge_geometry_MinimumBoundingRectangle r{};
  base::check(datamunge_geometry_minimum_bounding_rectangle(cpoints(p), p.size(), &r));
  return rect_of(r);
}
MinimumBoundingRectangleTrace minimum_bounding_rectangle_trace(
    const std::vector<Point2D>& p,
    std::size_t                 cap) {
  datamunge_geometry_MinimumBoundingRectangleTrace c{};
  base::check(datamunge_geometry_minimum_bounding_rectangle_trace(cpoints(p), p.size(), cap, &c));
  base::Handle<datamunge_geometry_MinimumBoundingRectangleTrace, datamunge_geometry_MinimumBoundingRectangleTrace_free>
                                owned(&c);
  MinimumBoundingRectangleTrace t;
  t.input = points_of(c.input, c.input_count);
  t.hull  = points_of(c.hull, c.hull_count);
  t.candidates.reserve(c.candidate_count);
  for (std::size_t i = 0; i < c.candidate_count; ++i) {
    const auto& k = c.candidates[i];
    t.candidates.push_back(
        {k.edge, {k.direction.x, k.direction.y}, k.min_u, k.max_u, k.min_v, k.max_v, k.area, k.selected});
  }
  t.result           = rect_of(c.result);
  t.projections      = c.projections;
  t.captured_entries = c.captured_entries;
  return t;
}
std::vector<Point2D> bounding_rectangle_demo(double w, double h, double theta) {
  datamunge_geometry_Point2D c[4];
  base::check(datamunge_geometry_bounding_rectangle_demo(w, h, theta, c));
  return points_of(c, 4);
}
} // namespace datamunge::geometry
