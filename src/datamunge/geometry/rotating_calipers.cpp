/// @file rotating_calipers.cpp
/// @brief Rotating-calipers diameter (wrapper over datamunge/geometry/rotating_calipers.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/rotating_calipers.h>
#include <datamunge/geometry/rotating_calipers.hpp>
/// @brief Canonical planar diameter implementation.
namespace datamunge::geometry {
/// @brief Private conversion helpers.
namespace {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D));
/// @brief Run the C kernel and copy its owned result.
/// @param points Borrowed complete original coordinates.
/// @param o Input/work/history policies.
/// @param capture Retain real events.
/// @return Owned hull, actual farthest pair and work.
DiameterRun solve(const std::vector<Point2D>& points, const DiameterOptions& o, bool capture) {
  const datamunge_geometry_DiameterOptions co{o.max_points, o.max_events, o.max_trace_entries};
  datamunge_geometry_DiameterRun           r{};
  base::check(datamunge_geometry_polygon_diameter_run(
      reinterpret_cast<const datamunge_geometry_Point2D*>(points.data()), points.size(), &co, capture ? 1 : 0, &r));
  const base::Handle<datamunge_geometry_DiameterRun, datamunge_geometry_DiameterRun_free> owned(&r);
  DiameterRun out;
  out.result = {{r.result.a.x, r.result.a.y}, {r.result.b.x, r.result.b.y}, r.result.distance};
  out.hull.reserve(r.hull_count);
  for (std::size_t i = 0; i < r.hull_count; ++i) out.hull.push_back({r.hull[i].x, r.hull[i].y});
  out.area_tests       = r.area_tests;
  out.pair_tests       = r.pair_tests;
  out.pointer_advances = r.pointer_advances;
  out.events.reserve(r.event_count);
  for (std::size_t i = 0; i < r.event_count; ++i) {
    const auto& e = r.events[i];
    out.events.push_back({static_cast<CaliperEventKind>(e.kind), e.first, e.second, e.next, e.area_sign, e.distance,
                          e.improved != 0});
  }
  return out;
}
} // namespace
DiameterRun polygon_diameter_run(const std::vector<Point2D>& p, const DiameterOptions& o) {
  return solve(p, o, false);
}
DiameterRun polygon_diameter_trace(const std::vector<Point2D>& p, const DiameterOptions& o) {
  return solve(p, o, true);
}
DiameterResult polygon_diameter(const std::vector<Point2D>& p) {
  return solve(p, {}, false).result;
}
std::vector<Point2D> diameter_example_cloud(unsigned seed) {
  datamunge_geometry_Point2D* raw = nullptr;
  base::check(datamunge_geometry_diameter_example_cloud(static_cast<std::uint32_t>(seed), &raw));
  const base::CBuffer<datamunge_geometry_Point2D> owned(raw);
  std::vector<Point2D> points;
  points.reserve(50);
  for (int i = 0; i < 50; ++i) points.push_back({raw[i].x, raw[i].y});
  return points;
}
} // namespace datamunge::geometry
