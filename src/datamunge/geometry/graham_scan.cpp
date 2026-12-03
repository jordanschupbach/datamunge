/// @file graham_scan.cpp
/// @brief Exact-sign Graham scan (wrapper over datamunge/geometry/graham_scan.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/graham_scan.h>
#include <datamunge/geometry/graham_scan.hpp>

namespace datamunge::geometry {
namespace {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D));
/// @brief C view of the points.
const datamunge_geometry_Point2D* cpoints(const std::vector<Point2D>& p) {
  return reinterpret_cast<const datamunge_geometry_Point2D*>(p.data());
}
/// @brief Owned C trace.
using Owned = base::Handle<datamunge_geometry_GrahamTrace, datamunge_geometry_GrahamTrace_free>;
/// @brief Hull points of a C result.
std::vector<Point2D> hull_of(const datamunge_geometry_GrahamTrace& c) {
  std::vector<Point2D> h;
  h.reserve(c.hull_count);
  for (std::size_t i = 0; i < c.hull_count; ++i) h.push_back({c.hull[i].x, c.hull[i].y});
  return h;
}
/// @brief Owned C++ analysis of a C result.
GrahamAnalysis analysis_of(const datamunge_geometry_GrahamTrace& c) {
  GrahamAnalysis a;
  a.hull = hull_of(c);
  a.input_indices.assign(c.input_indices, c.input_indices + c.hull_count);
  const auto& w = c.work;
  a.work        = {w.input_points,  w.distinct_points, w.lexicographic_comparisons, w.duplicate_comparisons,
                   w.pivot_comparisons, w.angular_tests, w.sweep_tests, w.pushes, w.pops, w.max_stack};
  return a;
}
/// @brief Runs the C kernel.
GrahamAnalysis run(const std::vector<Point2D>& points, ConvexHullOptions options, GrahamTrace* trace) {
  const datamunge_geometry_ConvexHullOptions o{options.max_points, options.max_events};
  datamunge_geometry_GrahamTrace             c{};
  base::check(datamunge_geometry_graham_scan_run(cpoints(points), points.size(), &o, trace ? 1 : 0, &c));
  Owned owned(&c);
  if (trace) {
    trace->ordered.reserve(c.ordered_count);
    for (std::size_t i = 0; i < c.ordered_count; ++i)
      trace->ordered.push_back({{c.ordered[i].point.x, c.ordered[i].point.y}, c.ordered[i].input_index});
    trace->events.reserve(c.event_count);
    for (std::size_t i = 0; i < c.event_count; ++i) {
      const auto& e = c.events[i];
      trace->events.push_back(
          {static_cast<HullAction>(e.action), e.candidate, e.point, e.a, e.b, e.turn, e.stack_size});
    }
  }
  return analysis_of(c);
}
} // namespace
std::vector<Point2D> graham_scan(std::vector<Point2D> points) {
  return run(points, {0, 0}, nullptr).hull;
}
std::vector<Point2D> graham_scan(std::vector<Point2D> points, long long& orientation_tests) {
  datamunge_geometry_GrahamTrace c{};
  long long                      counter = orientation_tests;
  base::check(datamunge_geometry_graham_scan_counted(cpoints(points), points.size(), &counter, &c));
  Owned owned(&c);
  auto  hull        = hull_of(c);
  orientation_tests = counter;
  return hull;
}
GrahamAnalysis graham_scan_analyze(const std::vector<Point2D>& points, ConvexHullOptions options) {
  return run(points, options, nullptr);
}
GrahamTrace graham_scan_trace(const std::vector<Point2D>& points, ConvexHullOptions options) {
  GrahamTrace t;
  t.analysis = run(points, options, &t);
  return t;
}
} // namespace datamunge::geometry
