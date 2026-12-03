/// @file jarvis_march.cpp
/// @brief Exact-sign Jarvis march (wrapper over datamunge/geometry/jarvis_march.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/jarvis_march.h>
#include <datamunge/geometry/jarvis_march.hpp>
namespace datamunge::geometry {
namespace {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D));
/// @brief C view of the points.
const datamunge_geometry_Point2D* cpoints(const std::vector<Point2D>& p) {
  return reinterpret_cast<const datamunge_geometry_Point2D*>(p.data());
}
/// @brief Owned C trace.
using Owned = base::Handle<datamunge_geometry_JarvisTrace, datamunge_geometry_JarvisTrace_free>;
/// @brief Hull points of a C result.
std::vector<Point2D> hull_of(const datamunge_geometry_JarvisTrace& c) {
  std::vector<Point2D> h;
  h.reserve(c.hull_count);
  for (std::size_t i = 0; i < c.hull_count; ++i) h.push_back({c.hull[i].x, c.hull[i].y});
  return h;
}
/// @brief Owned C++ analysis of a C result.
JarvisAnalysis analysis_of(const datamunge_geometry_JarvisTrace& c) {
  JarvisAnalysis a;
  a.hull = hull_of(c);
  a.input_indices.assign(c.input_indices, c.input_indices + c.hull_count);
  const auto& w = c.work;
  a.work        = {w.input_points,      w.distinct_points, w.sort_comparisons,  w.duplicate_comparisons,
                   w.orientation_tests, w.collinear_tests, w.candidate_updates, w.wrap_steps};
  return a;
}
/// @brief Runs the C kernel.
JarvisAnalysis run(const std::vector<Point2D>& points, ConvexHullOptions options, JarvisTrace* trace) {
  const datamunge_geometry_ConvexHullOptions o{options.max_points, options.max_events};
  datamunge_geometry_JarvisTrace             c{};
  base::check(datamunge_geometry_jarvis_march_run(cpoints(points), points.size(), &o, trace ? 1 : 0, &c));
  Owned owned(&c);
  if (trace) {
    trace->sorted.reserve(c.sorted_count);
    for (std::size_t i = 0; i < c.sorted_count; ++i)
      trace->sorted.push_back({{c.sorted[i].point.x, c.sorted[i].point.y}, c.sorted[i].input_index});
    trace->events.reserve(c.event_count);
    for (std::size_t i = 0; i < c.event_count; ++i) {
      const auto& e = c.events[i];
      trace->events.push_back({static_cast<JarvisAction>(e.action), e.step, e.origin, e.before, e.examined, e.after,
                               e.turn, e.farther});
    }
  }
  return analysis_of(c);
}
} // namespace
std::vector<Point2D> jarvis_march(std::vector<Point2D> points) {
  return run(points, {0, 0}, nullptr).hull;
}
std::vector<Point2D> jarvis_march(std::vector<Point2D> points, long long& orientation_tests) {
  datamunge_geometry_JarvisTrace c{};
  long long                      counter = orientation_tests;
  base::check(datamunge_geometry_jarvis_march_counted(cpoints(points), points.size(), &counter, &c));
  Owned owned(&c);
  auto  hull        = hull_of(c);
  orientation_tests = counter;
  return hull;
}
JarvisAnalysis jarvis_march_analyze(const std::vector<Point2D>& points, ConvexHullOptions options) {
  return run(points, options, nullptr);
}
JarvisTrace jarvis_march_trace(const std::vector<Point2D>& points, ConvexHullOptions options) {
  JarvisTrace out;
  out.analysis = run(points, options, &out);
  return out;
}
} // namespace datamunge::geometry
