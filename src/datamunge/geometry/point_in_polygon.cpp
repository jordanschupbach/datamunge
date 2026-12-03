/// @file point_in_polygon.cpp
/// @brief Even-odd ray decisions (wrapper over datamunge/geometry/point_in_polygon.h).
#include <datamunge/geometry/point_in_polygon.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/point_in_polygon.h>

#include <type_traits>

namespace datamunge::geometry {
namespace {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D) && std::is_standard_layout_v<Point2D>);
static_assert(static_cast<int>(PolygonLocation::Outside) == DATAMUNGE_GEOMETRY_POLYGON_OUTSIDE &&
              static_cast<int>(PolygonLocation::Boundary) == DATAMUNGE_GEOMETRY_POLYGON_BOUNDARY &&
              static_cast<int>(PolygonLocation::Inside) == DATAMUNGE_GEOMETRY_POLYGON_INSIDE);
/// @brief Runs the C traversal and converts its result.
PolygonRayTrace run(const Point2D& q, const std::vector<Point2D>& v, bool capture, std::size_t cap) {
  PolygonRayTrace out;
  if (capture && !(cap && v.size() > cap)) out.edges.reserve(v.size());
  datamunge_geometry_PolygonRayTrace c{};
  base::check(datamunge_geometry_point_in_polygon_run({q.x, q.y},
                                                      reinterpret_cast<const datamunge_geometry_Point2D*>(v.data()),
                                                      v.size(), capture ? 1 : 0, cap, &c));
  out.inside   = c.inside != 0;
  out.location = static_cast<PolygonLocation>(c.location);
  for (std::size_t i = 0; i < c.edge_count; ++i) {
    const auto& e = c.edges[i];
    out.edges.push_back({e.previous, e.current, e.straddles != 0, e.orientation, e.boundary != 0, e.toggled != 0,
                         e.inside_after != 0});
  }
  datamunge_geometry_PolygonRayTrace_free(&c);
  return out;
}
} // namespace
bool point_in_polygon(const Point2D& p, const std::vector<Point2D>& v) {
  return run(p, v, false, 0).inside;
}
PolygonLocation classify_point_in_polygon(const Point2D& p, const std::vector<Point2D>& v) {
  return run(p, v, false, 0).location;
}
PolygonRayTrace
point_in_polygon_trace(const Point2D& p, const std::vector<Point2D>& v, std::size_t cap) {
  return run(p, v, true, cap);
}
} // namespace datamunge::geometry
